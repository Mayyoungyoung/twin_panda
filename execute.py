"""Use a single verified initial snapshot. No camera or survey calls after planning."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import sys
import numpy as np
from skills import validated,map_program,upper_only,limit,load,snapshot,STAGES,digest
from vision import station as s,save_json,ready
from registration import stage_data
from frozen_skills import perform,complete


def check_plan(plan, profile, lib):
    for step in plan.steps:
        if not isinstance(step,str):
            limit(step,s,profile)
    return s.verify(plan,lib)


def deny_old_vision(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):
        return
    path=str(args[0])
    if ('/dev/video' in path or '/dev/v4l/' in path or '/anchors/' in path
        or ('/camera/' in path and not path.endswith('/run.json')) or '/sliding_table_runs/' in path or
        any(name in path for name in ('sliding_table_stop_reference.npz','sliding_table_pin1.npz',
                                      'sliding_table_full_refs.json'))):
        raise RuntimeError('historical station data forbidden')


def block_camera(*a,**kw):
    raise RuntimeError('camera access disabled after initial synchronization')


def preflight(data,program,lib):
    result={}
    for stage in STAGES:
        plan=complete(data[stage])
        count,seconds=check_plan(plan,program[stage],lib)
        for m in plan.steps:
            if isinstance(m,s.Motion) and not 0<m.seconds(m.points[0])<=100:
                raise ValueError('segment timing outside contract')
        result[stage]=dict(steps=count,seconds=seconds,profile=program[stage])
    return result


def verify_assembly(root,stage):
    # A pre-pick snapshot cannot tell whether a later release seated correctly.
    # The three dependent fits require a supervised check from outside the workcell.
    prompt={'stop':'挡板已平稳落座且没有架柱','pin1':'第一根销已稳定落座',
            'pin2':'第二根销已稳定落座，滑块立柱位置正常'}
    if stage not in prompt:
        return
    if not sys.stdin.isatty():
        raise RuntimeError('operator terminal required at HOME')
    answer=input('空爪 HOME。请在隔离区外确认'+prompt[stage]+'，输入 OK 继续，其他输入停止 > ')
    if answer.strip()!='OK' or (root/'STOP').exists():
        raise RuntimeError('assembly not confirmed')


def run_trial(root,program,scene,checks,*,after_stop=False):
    sys.addaudithook(deny_old_vision)
    s.capture=s.collect=s.localize=s.read_hover=s.pin_observe=block_camera
    s.cv2.VideoCapture=block_camera
    if not sys.stdin.isatty():
        raise RuntimeError('supervised execution requires interactive terminal')
    sensor=s.read_sensor()
    if after_stop:
        verify_assembly(root,'stop')
    if snapshot(root,after_stop=after_stop)!=scene:
        raise RuntimeError('snapshot changed')
    for key,relative in [('T_ee_cam.txt','handeye_result/T_ee_cam.txt'),('stereo_calib.npz','output/stereo_calib.npz')]:
        if hashlib.sha256((s.CALIB/relative).read_bytes()).hexdigest()!=scene['calibration'][key]:
            raise RuntimeError('active calibration changed; new survey required')
    data=stage_data(scene)
    print('Idle peak torque N m',ready(),flush=True)
    stages=STAGES[2:] if after_stop else STAGES
    folder_name='after_stop' if after_stop else 'robot'
    with s.session(s.HOST,'TwinSift',root/folder_name,video=False) as run:
        run.feedback=[]
        run.auto=True
        progress={}
        save_json(run.root/'initial.json',dict(scene_digest=digest(scene),camera_policy='initial_only',
                  stop_release_confirmed=after_stop,stages=stages))
        if after_stop:
            h=run.rec.hand.read_once()
            if h.is_grasped or not abs(h.width-load(root/'closeout/released.json')['width'])<.0004:
                raise RuntimeError('hand changed since release')
        original=run.play

        def guarded(plan):
            for step in plan.steps:
                if (root/'STOP').exists() or (run.root/'STOP').exists():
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
        for index,stage in enumerate(stages):
            s.check_home(run)
            upper_only(s)
            profile=program[stage]
            folder=run.root/stage
            folder.mkdir()
            save_json(folder/'localization.json',data[stage])
            save_json(folder/'preflight.json',checks[stage])
            print('Frozen initial pose',stage,data[stage]['pickup'],data[stage]['target'],flush=True)
            progress[stage]=perform(run,sensor,data[stage])
            s.check_home(run)
            progress[stage]['last_command']=len(run.targets)
            save_json(run.root/'progress.json',progress)
            print('Returned HOME. Remaining',stages[index+1:],flush=True)
            verify_assembly(root,stage)
            if stage in ('stop','pin1','pin2'):
                progress[stage]['confirmed_from_outside']=True
                save_json(run.root/'progress.json',progress)
        print('Motion complete. Physical result left to operator.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--after-stop',action='store_true',help='one supervised continuation after documented release and return')
    args=p.parse_args()
    root=args.out.resolve()
    scene=snapshot(root,after_stop=args.after_stop)
    chosen=root/'accepted.json' if (root/'accepted.json').exists() else root/'selected.json'
    entry=validated(root,chosen)
    upper_only(s)
    program=map_program(entry)
    checks=preflight(stage_data(scene),program,s.load_driver())
    if args.after_stop:
        if checks!=load(root/'preflight.json') or program!=load(root/'mapping.json'):
            raise RuntimeError('mapping or preflight changed')
    else:
        save_json(root/'mapping.json',program)
        save_json(root/'preflight.json',checks)
    print('Preflight complete',entry['proposal']['name'],list(program))
    if args.execute:
        with (Path.home()/'.twingraph_panda_sliding_table.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run_trial(root,program,scene,checks,after_stop=args.after_stop)


if __name__=='__main__':
    main()
