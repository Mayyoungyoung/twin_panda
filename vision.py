"""Only the first step may use the camera. Run with 901 system Python."""
import shutil
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
from skills import SURVEY_JOINT, PASSES

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime/skills'))
import sliding_table_full as station
import sliding_table_full_vision as vision
from sliding_table_session import save_json
import sliding_table_survey
from sliding_table_survey import capture, CENTER
from station_calibration import active
from sliding_table_motion import JointPlan, kinematics, straight_line

CALIB=active()
sliding_table_survey.CALIB=station.CALIB=CALIB
station.OBSERVE=station.HERE/'read_wrench.so'
START_TORQUE_LIMIT_NM=2.8
START_SAMPLES=250
# EE base XYZ in metres. Three passes, different lateral offsets, working distances
# and wrist azimuths. The cross view rotates the last joint by -90 degrees.
REGIONS={
    'parts':((.296,.217,.444),(.318,.271,.478),(.300,.264,.454)),
    'rail':((.510,.082,.395),(.485,.022,.433),(.493,.047,.415)),
    'handle':((.311,-.210,.453),(.328,-.142,.415),(.296,-.210,.448)),
}
POSITIONS=('left','right','cross')


def schedule(legacy=False):
    views={}
    for k in PASSES:
        for region,points in REGIONS.items():
            for i,point in enumerate(points):
                delta=np.zeros(3)
                if k==2:
                    delta=np.array([.004,-.006,.007])
                    if not legacy:
                        delta[2]={'parts':(.007,.007,.007),'rail':(.007,.029,.021),
                                  'handle':(.029,.007,.021)}[region][i]
                if k==3:
                    delta=np.array([.003,.011,-.021 if i!=1 else .010])
                    if region=='rail':
                        delta=np.array([.006,-.011,.027 if i==0 else -.011])
                    if region=='parts' and i==1:
                        delta=np.array([-.008,.003,.010])
                    if region=='parts' and i==0:
                        delta=np.array([.006,.013,-.018])
                name=f'r{k}_{region}_{POSITIONS[i]}'
                views[name]=dict(region=region,cycle=k,side=POSITIONS[i],
                                 xyz=(point+delta).tolist(),cross=i==2)
    return views


def route():
    # Group adjacent cross views to reduce wrist reversals.
    for k in PASSES:
        order=('parts_left','parts_right','parts_cross','rail_cross',
               'rail_left','rail_right','handle_right','handle_left','handle_cross')
        for key in order:
            yield f'r{k}_{key}'
        yield 'home'


def configuration(view):
    pose=kinematics(CENTER)[0]
    pose[:3,3]=view['xyz']
    q=straight_line(CENTER.copy(),pose)[0][-1].copy()
    if view['cross']:
        q[-1]-=np.pi/2
    return q


def survey_path(*,parts_only=False):
    plan=JointPlan(station.HOME)
    views=schedule()
    for name in route():
        if parts_only and name!='home' and views[name]['region']!='parts':
            continue
        plan.joint(station.HOME if name=='home' else configuration(views[name]),
                   .044 if parts_only else SURVEY_JOINT)
        m=plan.steps[-1]
        seconds=max(.4,m.seconds(m.points[0]))
        velocity=(m.points[-1]-m.points[0])/seconds
        peak=0.
        if m.seconds(m.points[0])>100:
            raise ValueError('survey segment duration')
        for q in np.linspace(*m.points,201):
            pose,jac=kinematics(q)
            xyz=pose[:3,3]
            peak=max(peak,float(np.linalg.norm(jac[:3]@velocity)))
            if not (np.all(xyz>[.26,-.23,.38]) and np.all(xyz<[.53,.28,.50])):
                raise ValueError(f'{name} outside high corridor {xyz}')
        if not np.isfinite(peak) or np.max(abs(velocity))*1.875/.4>1.7:
            raise ValueError('survey ramp outside envelope')
        cap=.08 if parts_only else .16
        if peak>cap:
            m.speed*=cap/peak
    print('Joint fractions',min(m.speed for m in plan.steps),max(m.speed for m in plan.steps))
    print('Survey segments and seconds',station.verify(plan,station.load_driver()))
    return plan


def capture_scene(dest,move):
    plan=survey_path() if move else None
    if move:
        ready()
    with station.session(station.HOST,'survey',dest,video=False) as run:
        station.check_home(run)
        for file in ('output/stereo_calib.npz','handeye_result/T_ee_cam.txt'):
            shutil.copy2(CALIB/file,dest)
        if move:
            save_json(dest/'views.json',schedule())
            for step,name in zip(plan.steps,route()):
                if (dest.parent/'STOP').exists() or run.rec.hand.read_once().is_grasped:
                    raise RuntimeError('survey interrupted')
                station.play(run,step,'survey')
                q,ee=run.current()
                if (not np.allclose(ee[:3,3],step.target[:3,3],atol=.002,rtol=0)
                    or not np.allclose(q,step.points[-1],atol=.005,rtol=0)):
                    raise RuntimeError('survey tracking error')
                if name!='home':
                    time.sleep(.6)
                    capture(run,name)
                else:
                    station.check_home(run)
        else:
            capture(run,'center')
        station.check_home(run)
        q,ee=run.current()
        save_json(dest/'hand.json',dict(width=run.rec.hand.read_once().width,q=q,ee=ee))
    subprocess.run([str(station.FFS),'-Bu',str(ROOT/'burst_depth.py'),str(dest)],check=True)


def check_start(samples,hand):
    if len(samples)!=START_SAMPLES:
        raise RuntimeError('incomplete idle sample window')
    state=samples[-1]
    wrench=np.asarray([row.O_F_ext_hat_K for row in samples])
    if wrench.shape!=(START_SAMPLES,6) or not np.isfinite(wrench).all():
        raise RuntimeError('invalid external wrench')
    peak=float(np.max(np.linalg.norm(wrench[:,3:],axis=1)))
    if peak>=START_TORQUE_LIMIT_NM:
        raise RuntimeError(f'idle torque peak {peak:.4f} N m must be below {START_TORQUE_LIMIT_NM} N m')
    if (any(not str(row.robot_mode).endswith('kIdle') for row in samples) or hand.is_grasped
        or not np.max(np.abs(np.subtract(state.q,station.HOME)))<.003
        or not np.max(np.abs(state.dq))<.04 or not np.max(np.linalg.norm(wrench[:,:3],axis=1))<7):
        raise RuntimeError('expected empty idle HOME and quiet wrench')
    return peak


def ready():
    from panda_py import libfranka
    robot=libfranka.Robot(station.HOST)
    samples=[robot.read_once() for _ in range(START_SAMPLES)]
    return check_start(samples,libfranka.Gripper(station.HOST).read_once())


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--survey',action='store_true')
    p.add_argument('--replay',type=Path)
    args=p.parse_args()
    station.cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    if args.replay and args.survey:
        p.error('replay cannot move')
    if not args.replay:
        capture_scene(args.out/'camera',args.survey)
    if args.survey or args.replay:
        from fusion import register
        register(args.out,args.replay)
