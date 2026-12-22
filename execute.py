"""Physical run. Requires an accepted pair of simulation receipts."""
import argparse
import fcntl
from pathlib import Path
import time
import numpy as np
from skills import (validated, map_program, upper_only, limit, load, check_registration,
                    STAGES, FREE, INSERT, JOINT)
from vision import station as s, save_json, ready


def check_plan(plan, profile, lib):
    for step in plan.steps:
        if not isinstance(step,str):
            limit(step,s,profile)
    return s.verify(plan,lib)


def checkpoint(root,program):
    src=root/'robot'
    meta=load(src/'run.json')
    history=load(src/'progress.json')
    commands=load(src/'commands.json')
    feedback=load(src/'feedback.json')[-1]
    last=history['carriage']['last_command']
    survey=commands[last:]
    if (meta.get('status')!='interrupted' or not meta.get('reason','').startswith('ValueError ')
        or list(history)!=['carriage'] or history['carriage']['mode']!='release'
        or (src/'stop/localization.json').exists()
        or load(src/'carriage/preflight.json')['profile']!=program['carriage']
        or feedback['step']!=last or feedback['held'] is not False
        or not np.allclose(commands[last-1]['q_final'],s.HOME,atol=1e-6)
        or len(survey)!=len(s.views('stop'))+1
        or any(c['stage']!='survey stop' or c['action']!='joint' or 'measured' not in c for c in survey)
        or not np.allclose(survey[-1]['q_final'],s.HOME,atol=1e-6)
        or not np.allclose(np.array(survey[-1]['measured'])[:3,3],
                           np.array(survey[-1]['target'])[:3,3],atol=.002)):
        raise RuntimeError('not a completed empty survey after carriage release')
    for filename in ('T_ee_cam.txt','stereo_calib.npz'):
        if (src/'carriage'/filename).read_bytes()!=(root/'camera'/filename).read_bytes():
            raise RuntimeError('calibration changed')
    return history,load(src/'carriage/localization.json')


def run_trial(root,program,resume=False):
    from sliding_table_skills import AssemblySkills
    scene=load(root/'scene.json')
    upper_only(s)
    refs=s.read(s.REF)
    sensor, lib=s.read_sensor(),s.load_driver()
    s.load_reference(s.ARCHIVE['stop'])
    progress,previous=checkpoint(root,program) if resume else ({},None)
    ready()
    if (root/'STOP').exists():
        raise RuntimeError('STOP present')
    folder=root/('resume_stop' if resume else 'robot')
    with s.session(s.HOST,'TwinSift',folder,video=False) as run:
        run.feedback=[]
        run.auto=True
        skills=AssemblySkills(s,run,sensor)
        if resume:
            save_json(run.root/'resume.json',dict(from_stage='carriage',source='robot'))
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
            if resume and stage=='carriage':
                continue
            s.check_home(run)
            print('Start',stage,flush=True)
            profile=dict(transit_m_s=FREE,contact_m_s=INSERT)
            folder=run.root/stage
            skills.observe(stage,folder,refs,lib)
            if stage=='pin1':
                s.inspect_stop(run,progress,folder)
            data=skills.localize(stage,folder,refs)
            check_registration(stage,data,scene)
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
    p.add_argument('--resume-stop',action='store_true',help='after a stopped empty survey only')
    args=p.parse_args()
    root=args.out.resolve()
    chosen=root/'accepted.json' if (root/'accepted.json').exists() else root/'selected.json'
    entry=validated(root,chosen)
    upper_only(s)
    program=map_program(entry)
    if args.resume_stop:
        checkpoint(root,program)
        print('Valid post-carriage checkpoint. Start with a new stop survey.')
    print('Verified',entry['proposal']['name'],list(program))
    save_json(root/'mapping.json',program)
    if args.execute:
        if not 0<=time.time()-(root/'camera/run.json').stat().st_mtime<3600:
            raise RuntimeError('resurvey required')
        with (Path.home()/'.twingraph_panda_sliding_table.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            s.cv2.setNumThreads(1)
            run_trial(root,program,args.resume_stop)


if __name__=='__main__':
    main()
