"""Physical run. Requires an accepted pair of simulation receipts."""
import argparse
import fcntl
from pathlib import Path
import time
import numpy as np
from skills import (validated, map_program, upper_only, limit, load, check_registration,
                    STAGES, FREE, INSERT, JOINT)
from vision import station as s, save_json


def ready():
    from panda_py import libfranka
    robot=libfranka.Robot(s.HOST)
    state=robot.read_once()
    hand=libfranka.Gripper(s.HOST).read_once()
    if (not str(state.robot_mode).endswith('kIdle') or hand.is_grasped
        or not np.max(np.abs(np.subtract(state.q,s.HOME)))<.003
        or not np.max(np.abs(state.dq))<.04 or not np.linalg.norm(state.O_F_ext_hat_K[:3])<7
        or not np.linalg.norm(state.O_F_ext_hat_K[3:])<1.5):
        raise RuntimeError('expected empty idle HOME and quiet wrench')


def check_plan(plan, profile, lib):
    for step in plan.steps:
        if not isinstance(step,str):
            limit(step,s,profile)
    return s.verify(plan,lib)


def run_trial(root,program):
    from sliding_table_skills import AssemblySkills
    scene=load(root/'scene.json')
    upper_only(s)
    refs=s.read(s.REF)
    sensor, lib=s.read_sensor(),s.load_driver()
    s.load_reference(s.ARCHIVE['stop'])
    ready()
    if (root/'STOP').exists():
        raise RuntimeError('STOP present')
    with s.session(s.HOST,'TwinSift',root/'robot',video=False) as run:
        run.feedback=[]
        run.auto=True
        skills=AssemblySkills(s,run,sensor)
        progress={}
        original=run.play

        def guarded(plan):
            for step in plan.steps:
                if (root/'STOP').exists():
                    raise RuntimeError('STOP before next command')
                if isinstance(step,str):
                    run.stage=step
                    continue
                limit(step,s,profile)
                if isinstance(step,s.Motion):
                    q,_=run.current()
                    if not np.allclose(q,step.points[0],atol=.005,rtol=0):
                        raise RuntimeError('discontinuous path')
                    if not np.isfinite(step.seconds(q)) or step.seconds(q)>100:
                        raise RuntimeError('motion duration out of bounds')
                single=s.JointPlan(s.HOME)
                single.steps=[step]
                original(single)
                if isinstance(step,s.Jaw) and step.action=='release' and run.rec.hand.read_once().is_grasped:
                    raise RuntimeError('release unconfirmed')
        run.play=guarded
        for index,stage in enumerate(STAGES):
            s.check_home(run)
            print('Start',stage,flush=True)
            profile=dict(transit_m_s=FREE,contact_m_s=INSERT)
            folder=run.root/stage
            skills.observe(stage,folder,refs,lib)
            if stage=='pin1':
                s.inspect_stop(run,progress,folder)
            data=skills.localize(stage,folder,refs)
            check_registration(stage,data,scene,root)
            if stage=='stop':
                delta=np.subtract(data['disparity']['raw']['rail'][0],previous['observations']['rail'][0])
                if not np.max(np.linalg.norm(delta[:,:2],axis=1))<=1.5:
                    raise RuntimeError('rail moved')
            if stage in ('pin2','handle'):
                seat=s.seat_observation(folder,previous)
                save_json(folder/'seat.json',seat)
                if seat['inspect'] or not np.isfinite(seat.get('head_above_plate_mm',np.nan)):
                    raise RuntimeError('pin head requires inspection')
            upper_only(s)
            profile=program[stage]
            skills.preflight(data,lib)
            checked=check_plan(s.complete(data),profile,lib)
            save_json(folder/'preflight.json',dict(steps=checked[0],seconds=checked[1],profile=profile))
            s.check_home(run)
            progress[stage]=skills.execute(data)
            s.check_home(run)
            progress[stage]['last_command']=len(run.targets)
            save_json(run.root/'progress.json',progress)
            previous=data
            print('Returned HOME. Remaining',STAGES[index+1:],flush=True)
        print('Motion complete. Physical result left to operator.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    root=args.out.resolve()
    chosen=root/'selected.json'
    entry=validated(root,chosen)
    upper_only(s)
    program=map_program(entry)
    print('Verified',entry['proposal']['name'],list(program))
    save_json(root/'mapping.json',program)
    if args.execute:
        if not 0<=time.time()-(root/'camera/run.json').stat().st_mtime<3600:
            raise RuntimeError('resurvey required')
        with (Path.home()/'.twingraph_panda_sliding_table.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            s.cv2.setNumThreads(1)
            run_trial(root,program)


if __name__=='__main__':
    main()
