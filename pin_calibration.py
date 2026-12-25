"""901 pin calibration. Default preview is offline. Survey and lift are separate."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from vision import (station as s, CALIB, ROOT, save_json, JointPlan, kinematics,
                    ready, schedule, route, configuration, capture, survey_path)
from registration import check_burst, pin_pick_pose, PIN_PICK_Z_MM
from fusion import one_view, fuse_features, sha
from precision import offsets
from skills import load, check_survey_age
import sliding_table_teach as teach

PINS={'pin1':pin_pick_pose(teach.PIN_1),'pin2':pin_pick_pose(teach.PIN_2)}
# Placement hints for simulation only. Do not use them in acquisition.
NOMINAL={'pin1':[212.,316.],'pin2':[212.,197.]}
FILES={'stereo_calib.npz':'output/stereo_calib.npz','T_ee_cam.txt':'handeye_result/T_ee_cam.txt'}


def check_area(xy):
    right,left=[np.asarray(xy[k],float) for k in PINS]
    if not (right.shape==left.shape==(2,) and abs(right[0]-left[0])<=15
            and 103<=right[1]-left[1]<=135
            and all(196<=p[0]<=226 for p in (right,left))
            and 302<=right[1]<=329 and 184<=left[1]<=211):
        raise ValueError('check upright pins in their separate source holders')


def pickup(pin,xy):
    # End with a vertical lift above this holder. No transfer or release.
    check_area(xy)
    pick=PINS[pin].copy()
    pick[:2,3]=np.asarray(xy[pin])*.001
    plan=JointPlan(s.HOME)
    s.overhead(plan,pick,100,s.SEEDS[pin][0])
    m=plan.steps[0]
    m.speed=.011
    velocity=(m.points[-1]-m.points[0])/m.seconds(m.points[0])
    peak=0.
    for q in np.linspace(*m.points,201):
        T,J=kinematics(q)
        if not (T[2,3]>pick[2,3]+.095 and np.all(np.isfinite(J))):
            raise ValueError('approach not above pickup clearance')
        peak=max(peak,np.linalg.norm(J[:3]@velocity))
    m.speed*=min(1.,.03/max(peak,1e-9))
    plan.steps.append(s.Jaw('open',.046,.0025))
    plan.line(s.above(pick,20),.003)
    # Inspect tracking and contact before entering the newly lowered zone.
    plan.line(s.above(pick,5),.001)
    plan.line(pick,.001)
    plan.steps.append(s.Jaw('grasp',.018,.0025,9.))
    plan.line(s.above(pick,100),.002)
    return plan


def preflight(plan):
    # Inspect the actual sampled prefix, including the final held pose.
    lib=s.load_driver()
    q=np.array(s.HOME)
    peak=0.
    seconds=0.
    pick=plan.steps[-3].target
    if not np.isclose(pick[2,3]*1000,PIN_PICK_Z_MM,atol=1e-6,rtol=0):
        raise ValueError('unexpected pickup height')
    for step in plan.steps:
        if isinstance(step,s.Jaw):
            continue
        if not np.allclose(q,step.points[0],atol=1e-6,rtol=0):
            raise ValueError('joint discontinuity')
        t=step.seconds(q)
        ts=np.arange(0,max(.4,t)+.56,.001)
        path=np.empty((len(ts),7))
        s.check(lib.joint_sample(step.coeff,len(step.coeff),t,q,ts,len(ts),path))
        dq=np.diff(path,axis=0)*1000
        if not (np.max(abs(dq)/s.JOINT_RATES)<.045 and np.max(abs(np.diff(dq,axis=0)))*1000<1.7
                and np.allclose(path[-1],step.points[-1],atol=1e-6)):
            raise ValueError('joint profile outside calibration envelope')
        poses=np.array([kinematics(p)[0] for p in path[::10]])
        xyz=poses[:,:3,3]
        speed=np.max(np.linalg.norm(np.diff(xyz,axis=0),axis=1))*1e5
        if not (speed<31 and np.isfinite(xyz).all() and xyz[:,2].min()>.064):
            raise ValueError('pickup path bounds')
        if step.linear_time is not None and (
                np.max(abs(xyz[:,:2]-pick[:2,3]))>.00025
                or np.max(abs(poses[:,:3,2]-[0,0,-1]))>1e-5):
            raise ValueError('nonvertical pickup path')
        peak=max(peak,speed)
        seconds+=t+.55
        q=path[-1]
    return dict(arm_seconds=seconds,peak_mm_s=peak,pick_ee=pick.tolist(),
                final_ee=kinematics(q)[0].tolist())


def specs():
    return {k:v for k,v in schedule().items() if v['region']=='parts'}


def check_stop(root):
    if any((d/'STOP').exists() for d in (root,root.parent,root/'camera',root/'held')):
        raise RuntimeError('stop requested')


def valid_pair(frame):
    if frame is None or frame.shape!=(720,2560,3):
        return False
    for eye in np.split(frame[::4].astype('f'),2,axis=1):
        dy,dx=[np.abs(np.diff(eye,axis=i)).mean() for i in (0,1)]
        if dy<.5 or (dx>10 and dx>10*dy):
            return False
    return True


def stationary_capture(run,name,held):
    folder=run.root/name
    def healthy():
        return all(valid_pair(s.cv2.imread(str(folder/f'pair{i}.png'))) for i in range(3))
    check_stop(run.root.parent)
    try:
        capture(run,name)
    except RuntimeError as exc:
        if str(exc)!='腕部相机无画面' or not folder.is_dir() or any(folder.iterdir()):
            raise
    else:
        if healthy():
            return
    print('Rejected camera burst, one stationary retry',name)
    folder.rename(run.root.parent/(run.root.name+'_'+name.replace('/','_')+'_rejected'))
    time.sleep(.8)
    check_stop(run.root.parent)
    if bool(run.rec.hand.read_once().is_grasped)!=held:
        raise RuntimeError('grip changed during camera retry')
    capture(run,name)
    if not healthy():
        raise RuntimeError('unusable stereo image after retry')


def survey(root):
    plan=survey_path(parts_only=True)
    views=specs()
    names=[name for name in route() if name=='home' or name in views]
    if len(names)!=len(plan.steps):
        raise RuntimeError('route mismatch')
    root.mkdir(parents=True,exist_ok=False)
    cam=root/'camera'
    check_stop(root)
    ready()
    with s.session(s.HOST,'survey',cam,video=False) as run:
        s.check_home(run)
        for f,rel in FILES.items():
            shutil.copy2(CALIB/rel,cam/f)
        save_json(cam/'views.json',views)
        for step,name in zip(plan.steps,names):
            check_stop(root)
            if run.rec.hand.read_once().is_grasped:
                raise RuntimeError('not empty')
            s.play(run,step,'pin calibration survey')
            q,ee=run.current()
            if not (np.allclose(q,step.points[-1],atol=.005,rtol=0)
                    and np.allclose(ee[:3,3],step.target[:3,3],atol=.002,rtol=0)):
                raise RuntimeError('survey tracking')
            if name=='home':
                s.check_home(run)
            else:
                time.sleep(.7)
                stationary_capture(run,name,False)
    subprocess.run([str(s.FFS),'-Bu',str(ROOT/'burst_depth.py'),str(cam)],check=True)
    locate(root)


def evidence(root):
    cam=root/'camera'
    if load(cam/'views.json')!=specs():
        raise ValueError('unexpected viewpoints')
    hashes={key:sha(cam/key) for key in (*FILES,'run.json','views.json')}
    for file,rel in FILES.items():
        if hashes[file]!=sha(CALIB/rel):
            raise ValueError('active calibration changed')
    meta=load(cam/'run.json')
    last=meta['start_monotonic_ns']
    for name,view in specs().items():
        f=cam/name
        times=check_burst(f)
        q=configuration(view)
        if not last<times[0]<times[-1]<meta['end_monotonic_ns']:
            raise ValueError('burst outside session')
        last=times[-1]
        for state in load(f/'state.json'):
            if not (np.max(np.abs(state['dq']))<.04 and np.allclose(state['q'],q,atol=.005,rtol=0)
                    and np.allclose(state['O_T_EE'],kinematics(q)[0],atol=.005,rtol=0)):
                raise ValueError('wrong observation pose')
        for item in ('state.json','times.json','depth_m.npy','pair0.png','pair1.png','pair2.png'):
            hashes[name+'/'+item]=sha(f/item)
    return hashes


def locate(root):
    hashes=evidence(root)
    rows={name:one_view(root/'camera'/name,v,pins_only=True) for name,v in specs().items()}
    bias=offsets(list(rows.values()))
    if not np.linalg.norm(bias)<=12:
        raise ValueError('inconsistent stereo offsets')
    xy,quality=fuse_features(rows,{'parts':bias},True,PINS)
    check_area(xy)
    save_json(root/'pin_scan.json',dict(xy_mm=xy,quality=quality,views=rows,
                                        bias_mm=bias,hashes=hashes))
    print('Fresh pickup centers mm',xy)
    return xy,hashes

def fresh(root,hashes):
    check_stop(root)
    if (root/'held').exists():
        raise ValueError('pickup already attempted')
    check_survey_age(root/'camera/run.json',hashes['run.json'],time.time())
    # A shorter window for this stationary two-pin setup.
    meta=load(root/'camera/run.json')
    if not 0<time.monotonic_ns()-meta['end_monotonic_ns']<900_000_000_000:
        raise RuntimeError('new scan required')


def feedback(run,sensor,pin,held,baseline):
    obs=s.feedback(run,sensor,pin,held)
    axis=obs['measured'][:3,2]
    tilt=np.degrees(np.arctan2(np.linalg.norm(axis[:2]),-axis[2]))
    if not tilt<.25:
        raise RuntimeError(f'pin EE tilt {tilt:.3f} deg')
    if (np.linalg.norm(obs['delta_mm'])>1.5 or np.linalg.norm(obs['wrench'][:3])>=7
            or np.linalg.norm(obs['wrench'][3:])>=2.8):
        raise RuntimeError('pin calibration feedback limit')
    if held and not (abs(obs['width']-.01674)<=.0006 and
                     (baseline is None or abs(obs['width']-baseline)<.0003)):
        raise RuntimeError('unstable grasp')
    return obs


def lift(root,pin):
    recorded=load(root/'pin_scan.json')
    fresh(root,recorded['hashes'])
    if evidence(root)!=recorded['hashes']:
        raise RuntimeError('changed scan')
    xy,hashes=locate(root)
    plan=pickup(pin,xy)
    report=preflight(plan)
    print(pin,xy[pin],report)
    confirm('One low-speed pickup. Stops holding the pin above its own holder. '
            'Check clear area, unchanged fixture, supervision, E-stop and recovery plan.',pin)
    fresh(root,hashes)
    sensor=s.read_sensor()
    ready()
    with s.session(s.HOST,'pin_lift',root/'held',video=False) as run:
        s.check_home(run)
        run.feedback=[]
        held=False
        baseline=None
        save_json(run.root/'preflight.json',dict(pin=pin,xy=xy,preview=report,hashes=hashes))
        for step in plan.steps:
            check_stop(root)
            if bool(run.rec.hand.read_once().is_grasped)!=held:
                raise RuntimeError('unexpected grasp state')
            s.play(run,step,pin)
            if isinstance(step,s.Jaw):
                held=step.action=='grasp'
            obs=feedback(run,sensor,pin,held,baseline)
            if isinstance(step,s.Motion) and step.target[2,3]<.10:
                if (np.linalg.norm(obs['delta_mm'])>.7
                        or s.contact(obs['delta_mm'][2],obs['wrench'][2])):
                    raise RuntimeError('pickup approach tracking/contact')
            if held and baseline is None:
                baseline=obs['width']
        for k in range(2):
            time.sleep(.7)
            check_stop(root)
            before=feedback(run,sensor,pin,True,baseline)
            stationary_capture(run,f'burst{k}',True)
            check_burst(run.root/f'burst{k}')
            after=feedback(run,sensor,pin,True,baseline)
            if not np.allclose(before['measured'],after['measured'],atol=.0003,rtol=0):
                raise RuntimeError('unexpected motion during capture')
        print('Holding above source. No release or transfer commanded.')


def confirm(prompt,token):
    if not sys.stdin.isatty() or input(prompt+' Type '+token+': ')!=token:
        raise RuntimeError('operator confirmation required')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',nargs='?',default='preview',choices=['preview','survey','lift'])
    p.add_argument('root',type=Path,nargs='?')
    p.add_argument('--pin',choices=PINS)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    s.cv2.setNumThreads(1)
    if args.mode=='preview':
        survey_path(parts_only=True)
        for key in PINS:
            print(key,preflight(pickup(key,NOMINAL)))
    elif not args.execute or not args.root:
        p.error('need a run path and explicit --execute')
    elif args.mode=='survey':
        confirm('Empty HOME, clear work area, supervised calibration survey only.','SURVEY')
        survey(args.root.resolve())
    elif not args.pin:
        p.error('select one pin')
    else:
        lift(args.root.resolve(),args.pin)
