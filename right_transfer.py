"""Right pin only. Verified lift -> two inspection heights. No insertion or release."""
from pathlib import Path
import argparse
import time
import numpy as np
from pin_calibration import (s,kinematics,JointPlan,check_stop,load,save_json,check_burst,
                             feedback,stationary_capture,pickup,confirm,FILES,CALIB,sha)
from right_hole import upright
from relative_check import reference
from pin_silhouette import analyze


def travel(q):
    p=JointPlan(q)
    t=upright()
    t[:3,3]=[.536,.015,.184]
    s.overhead(p,t,0,s.SEEDS['pin1'][1])
    p.steps[0].speed=.022
    p.line(s.at_z(t,150),.004)
    p.line(s.at_z(t,120),.003)
    return p


def preview(plan, *, inspection_xy=(.536,.015)):
    lib=s.load_driver()
    seconds=peak=0.
    for step in plan.steps:
        q=step.points[0]
        t=step.seconds(q)
        if not 0<t<90:
            raise ValueError('duration')
        ts=np.arange(0,t+.56,.001)
        path=np.empty((len(ts),7))
        s.check(lib.joint_sample(step.coeff,len(step.coeff),t,q,ts,len(ts),path))
        dq=np.diff(path,axis=0)*1000
        samples=np.array([kinematics(k)[0] for k in path[::10]])
        xyz=samples[:,:3,3]
        tips=xyz+.071*samples[:,:3,2]
        peak=max(peak,float(np.max(np.linalg.norm(np.diff(xyz,axis=0),axis=1))*1e5))
        if not (np.max(abs(dq)/s.JOINT_RATES)<.045 and np.max(abs(np.diff(dq,axis=0)))*1000<1.7
                and peak<40 and np.all(xyz>[.18,-.015,.119]) and np.all(xyz<[.55,.37,.41])
                and np.allclose(kinematics(path[-1])[0],step.target,atol=1e-6,rtol=0)):
            raise ValueError('transfer envelope')
        if step.linear_time is None:
            if not tips[:,2].min()>.090:
                raise ValueError('transfer height')
        elif np.max(abs(xyz[:,:2]-inspection_xy))>.00025 or tips[:,2].min()<.048:
            raise ValueError('inspection height')
        seconds+=t+.55
    return dict(peak_mm_s=peak,arm_s=seconds)


def check_reference(root):
    check_stop(root)
    src=root/'source'
    check_stop(src)
    for name,rel in FILES.items():
        if not sha(root/'holes'/name)==sha(src/'camera'/name)==sha(CALIB/rel):
            raise ValueError('calibration changed')
    holes=reference(root)
    if (holes['model']['max_holdout_mm']>=.5 or
        not 0<time.monotonic_ns()-load(root/'holes/run.json')['end_monotonic_ns']<3600e9):
        raise ValueError('expired or inconsistent hole evidence')
    return holes


def held_start(root,baseline,expected):
    from panda_py import libfranka
    arm=libfranka.Robot(s.HOST)
    hand=libfranka.Gripper(s.HOST).read_once()
    rows=[arm.read_once() for _ in range(250)]
    w=np.array([r.O_F_ext_hat_K for r in rows])
    if not (hand.is_grasped and abs(hand.width-baseline)<.0003 and abs(hand.width-.01674)<=.0006
            and all(str(r.robot_mode).endswith('kIdle') for r in rows)
            and np.max(np.abs([r.dq for r in rows]))<.04
            and np.max(abs(np.array([r.q for r in rows])-expected))<.003
            and np.max(np.linalg.norm(w[:,:3],axis=1))<7
            and np.max(np.linalg.norm(w[:,3:],axis=1))<2.8):
        raise RuntimeError('unexpected holding state')
    return np.array(rows[-1].q_d)


def transfer(root,expected):
    src=root/'source'
    evidence=analyze(src)
    pre=load(src/'held/preflight.json')
    if (evidence['pin']!='pin1' or evidence['median_tilt_deg']>=1.5 or
            evidence['max_static_deviation_mm']>=.25 or
            np.linalg.norm(evidence['median_tip_ee_mm'][:2])>4 or
            not 54<evidence['median_tip_ee_mm'][2]<70 or
            not 0<time.monotonic_ns()-load(src/'held/run.json')['end_monotonic_ns']<900e9
            or pre['hashes']!=load(src/'pin_scan.json')['hashes']):
        raise ValueError('invalid lift')
    save_json(src/'silhouette_candidate.json',evidence)
    baseline=next(x['width'] for x in load(src/'held/feedback.json') if x['held'])
    confirm('Supervised right pin to inspection heights only, no contact.','TRANSFER')
    check_reference(root)
    if not 0<time.monotonic_ns()-load(src/'held/run.json')['end_monotonic_ns']<900e9:
        raise ValueError('lift expired')
    q=held_start(root,baseline,expected)
    plan=travel(q)
    checked=preview(plan)
    sensor=s.read_sensor()
    folder=root/'approach'
    with s.session(s.HOST,'right_hover',folder,video=False) as run:
        run.feedback=[]
        save_json(folder/'preview.json',checked)
        feedback(run,sensor,'pin1',True,baseline)
        for step,name in zip(plan.steps,[None,'z150','z120']):
            check_stop(root)
            check_stop(src)
            check_stop(folder)
            hand=run.rec.hand.read_once()
            if not hand.is_grasped or abs(hand.width-baseline)>=.0003:
                raise RuntimeError('grasp changed')
            s.play(run,step,'right hover')
            obs=feedback(run,sensor,'pin1',True,baseline)
            if np.linalg.norm(obs['delta_mm'])>.7 or s.contact(obs['delta_mm'][2],obs['wrench'][2]):
                raise RuntimeError('transfer tracking/contact')
            if name:
                (folder/name).mkdir()
                for i in range(2):
                    check_stop(root)
                    time.sleep(.7)
                    path=f'{name}/burst{i}'
                    stationary_capture(run,path,True)
                    check_burst(folder/path)
                    feedback(run,sensor,'pin1',True,baseline)
    print('Holding at inspection height')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--transfer',action='store_true')
    a=p.parse_args()
    root=a.root.resolve()
    check_reference(root)
    xy=load(root/'source/pin_scan.json')['xy_mm']
    q=pickup('pin1',xy).q
    print(preview(travel(q)))
    if a.transfer:
        transfer(root,q)
