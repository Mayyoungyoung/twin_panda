"""901 /usr/bin/python3. High survey and offline stereo registration."""
import sys
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'runtime/skills'))
import sliding_table_full as station
import sliding_table_full_vision as vision
from sliding_table_session import save_json
from sliding_table_survey import capture, CALIB, view_q
from sliding_table_motion import JointPlan, kinematics

station.OBSERVE=station.HERE/'read_wrench.so'

VIEWS = ('parts','parts2','parts90','rail','rail2','rail90','handle','handle2','handle90')
START_TORQUE_LIMIT_NM = 1.8
START_SAMPLES = 250


def survey_path():
    plan = JointPlan(station.HOME)
    for name in (*VIEWS, None):
        plan.joint(view_q(name) if name else station.HOME, .022)
        m = plan.steps[-1]
        for q in np.linspace(*m.points, 201):
            xyz = kinematics(q)[0][:3, 3]
            if not (np.all(xyz > [.26, -.23, .38]) and np.all(xyz < [.53, .28, .50])):
                raise ValueError('survey outside high corridor')
    print('Survey segments and seconds', station.verify(plan, station.load_driver()))
    return plan


def capture_scene(dest, move):
    import shutil
    if move:
        ready()
    plan = survey_path() if move else None
    with station.session(station.HOST, 'survey', dest, video=False) as run:
        station.check_home(run)
        for file in ('output/stereo_calib.npz', 'handeye_result/T_ee_cam.txt'):
            shutil.copy2(CALIB/file, dest)
        capture(run, 'center')
        if move:
            for step, name in zip(plan.steps, (*VIEWS, None)):
                if (dest.parent/'STOP').exists() or run.rec.hand.read_once().is_grasped:
                    raise RuntimeError('survey interrupted')
                station.play(run, step, 'survey')
                _, ee = run.current()
                if not np.allclose(ee[:3, 3], step.target[:3, 3], atol=.002, rtol=0):
                    raise RuntimeError('survey tracking error')
                if name:
                    capture(run, name)
        station.check_home(run)
        save_json(dest/'hand.json', dict(width=run.rec.hand.read_once().width))
    subprocess.run([str(station.FFS), '-Bu', str(ROOT/'burst_depth.py'), str(dest)], check=True)


def register(dest, home):
    from registration import check_burst
    from sliding_table_vision import solve
    # Estimate the wrist XY bias from independent 90-degree observations this run.
    if home.resolve()!=(dest/'camera').resolve() or home.is_symlink():
        raise ValueError('expected a fresh local survey')
    rows,raw=[],{}
    for name in ('center',*VIEWS):
        check_burst(home/name)
        tag=name.rstrip('029')
        tags={'parts':('pin1','pin2','stop','carriage'),'rail':('rail',),
              'handle':('handle',),'center':('carriage',)}[tag]
        ee=np.array(vision.read(home/name/'state.json')[0]['O_T_EE'])
        a=np.arctan2(ee[1,0],ee[0,0])
        rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        for key in tags:
            xyz=vision.observe(home/name,key)
            if name=='center':
                raw['center']=xyz[0]
            elif not name.endswith('90'):
                raw.setdefault(key,[]).append(xyz)
            for i,p in enumerate(xyz):
                label=key+str(i+1) if len(xyz)==2 else key
                rows.append(dict(tag=label,view=name,rotation=rot,xyz=p))
    result=solve(rows)
    c=result['centers_mm']
    if (not np.isfinite(result['bias_mm']).all() or np.linalg.norm(result['bias_mm'])>12
        or max(result['spread_mm'].values())>2.2
        or np.linalg.norm(raw['center'][:2]-raw['carriage'][0][0,:2])>7):
        raise ValueError('initial survey lacks cross-view agreement')
    for tag in ('rail','stop'):
        c[tag]=(c[tag+'1']+c[tag+'2'])/2
    save_json(dest/'localization.json',result)
    carriage=c['carriage']
    parts=c
    def angle(key):
        x,y = np.subtract(c[key+'2'],c[key+'1'])
        return np.arctan2(y,x)
    a = angle('rail') + np.pi/2
    # CAD guide holes at (-92, +/-32) mm in guide frame.
    guide = np.array(c['rail']) + 92*np.array([np.cos(a),np.sin(a)])
    poses = dict(guide_base=[*guide,np.degrees(a)], end_stop=[*c['stop'],np.degrees(angle('stop'))-90],
                 carriage=[*carriage,0], handle=[*parts['handle'],0],
                 pin_right=[*parts['pin1'],0], pin_left=[*parts['pin2'],0])
    if not np.isfinite(list(poses.values())).all():
        raise ValueError('nonfinite scene')
    state = vision.read(home/'center/state.json')[0]
    hand = vision.read(home/'hand.json')
    save_json(dest/'scene.json', dict(poses_base_mm_deg=poses, q=state['q'], width=hand['width'],
        live=True, raw=raw, home=str(home),
        assumptions='CAD heights, upright parts and nominal carriage yaw. Holders concentric with pins.'))
    print(poses)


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


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--survey',action='store_true')
    args = p.parse_args()
    station.cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    home=args.out/'camera'
    capture_scene(home,args.survey)
    if args.survey:
        register(args.out,home)
