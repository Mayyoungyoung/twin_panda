"""Empty-gripper measurement of the seated upper plate. No jaw commands."""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from pin_calibration import (s, JointPlan, FILES, CALIB, save_json, ready, kinematics,
                             stationary_capture, check_stop, confirm, teach)
from registration import vertical_pin_pose, check_burst


def upright():
    _,goal=s.assembly_module.pin_goals(0,teach.PIN_1,teach.PIN_1_PLACE)
    return vertical_pin_pose(goal)


def survey_plan():
    goal=upright()
    goal[:3,3]=[.536,.015,.260]
    plan=JointPlan(s.HOME)
    s.overhead(plan,goal,0,s.SEEDS['pin1'][1])
    plan.steps[0].speed=.022
    for z in [200,150,120,200,260]:
        plan.line(s.at_z(goal,z),.006)
    plan.joint(s.HOME,.022)
    s.verify(plan,s.load_driver())
    for step in plan.steps:
        q=step.points[0]
        t=step.seconds(q)
        ts=np.arange(0,t+.56,.001)
        path=np.empty((len(ts),7))
        s.check(s.load_driver().joint_sample(step.coeff,len(step.coeff),t,q,ts,len(ts),path))
        dq=np.diff(path,axis=0)*1000
        xyz=np.array([kinematics(k)[0][:3,3] for k in path[::10]])
        if not (np.max(abs(dq)/s.JOINT_RATES)<.045 and np.max(abs(np.diff(dq,axis=0)))*1000<1.7
                and np.max(np.linalg.norm(np.diff(xyz,axis=0),axis=1))<.00035
                and np.all(xyz>[.37,-.02,.119]) and np.all(xyz<[.55,.035,.475])
                and (xyz[:,2].min()>.25 or np.max(abs(xyz[:,:2]-goal[:2,3]))<.00025)):
            raise ValueError('outside empty survey path')
    return plan


def capture_holes(root,plan):
    check_stop(root)
    ready()
    folder=root/'holes'
    with s.session(s.HOST,'seated_holes',folder,video=False) as run:
        s.check_home(run)
        for file,rel in FILES.items():
            shutil.copy2(CALIB/rel,folder/file)
        for step,name in zip(plan.steps,['z260','z200','z150','z120','back200',None,None]):
            check_stop(root)
            check_stop(folder)
            h=run.rec.hand.read_once()
            if h.is_grasped or not .045<h.width<.083 or np.max(abs(run.current()[0]-step.points[0]))>.003:
                raise RuntimeError('unexpected start state')
            s.play(run,step,'empty seated plate survey')
            q,ee=run.current()
            if not (np.max(abs(q-step.points[-1]))<.003
                    and np.linalg.norm(ee[:3,3]-step.target[:3,3])<.0015
                    and np.linalg.norm(ee[:3,2]-[0,0,-1])<.0044):
                raise RuntimeError('pose tracking')
            if name:
                time.sleep(.7)
                stationary_capture(run,name,False)
                check_burst(folder/name)
        s.check_home(run)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    plan=survey_plan()
    print('Empty inspection',s.verify(plan,s.load_driver()))
    if args.execute:
        confirm('Empty HOME, supervised area clear for right hole survey.','HOLES')
        capture_holes(args.root.resolve(),plan)
