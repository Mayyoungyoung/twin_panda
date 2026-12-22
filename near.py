"""Collect a same-run near view before pickup, following only the commissioned approach corridor."""
from types import SimpleNamespace
import time
import numpy as np
from vision import station as s, save_json
from registration import check_burst
import sliding_table_stop_alignment as alignment


def empty_path(data):
    stage=data['stage']
    if stage not in ('stop','pin1'):
        raise ValueError(stage)
    # Skip the pick descent and ascent. Recompute the transfer from the exact
    # raised joint configuration and compare it to the preflighted transport.
    held=s.approach(data)
    p=s.JointPlan(s.HOME)
    p.joint(held.steps[1].points[-1],held.steps[1].speed)
    for step in held.steps[-3:]:
        if step.linear_time is None:
            p.joint(step.points[-1],step.speed)
        else:
            p.line(step.target,step.speed)
            p.steps[-1].linear_time=max(step.linear_time,p.steps[-1].linear_time)
        if np.max(abs(step.points-p.steps[-1].points))>.005:
            raise ValueError('empty reference outside verified transfer corridor')
    top=p.steps[-1].target
    expected=s.stop_center_path(p,top,(0.,0.)) if stage=='stop' else top
    if expected[2,3] < (.020 if stage=='stop' else .0729):
        raise ValueError('invalid hover height')
    n=len(p.steps)
    for m in reversed(p.steps[:]):
        p.steps.append(s.Motion(m.points[::-1].copy(),s.kinematics(m.points[0])[0],m.speed,m.linear_time))
    return p,n,expected


def frames(folder):
    check_burst(folder)
    images=[s.cv2.imread(str(folder/f'pair{i}.png')) for i in range(3)]
    if any(im is None or im.shape!=(720,2560,3) for im in images):
        raise ValueError('invalid near burst')
    return [s.cv2.cvtColor(im,s.cv2.COLOR_BGR2GRAY) for im in images]


def capture_static(run,folder,name,holding):
    q,ee=run.current()
    before=run.rec.hand.read_once()
    if bool(before.is_grasped)!=holding:
        raise RuntimeError('unexpected gripper state')
    s.capture(SimpleNamespace(root=folder,rec=run.rec),name)
    q1,ee1=run.current()
    after=run.rec.hand.read_once()
    if (bool(after.is_grasped)!=holding or abs(before.width-after.width)>.0003
        or not np.allclose(q,q1,atol=.0001,rtol=0)
        or not np.linalg.norm(ee[:3,3]-ee1[:3,3])<=.0001):
        raise RuntimeError('unstable during capture')
    return ee1


def empty_survey(run,folder,data,sensor,lib,profile,check_plan):
    plan,n,expected=empty_path(data)
    from copy import deepcopy
    checked=deepcopy(plan)
    count,seconds=check_plan(checked,profile,lib)
    if any(m.seconds(m.points[0])>100 for m in checked.steps):
        raise RuntimeError('reference path timing')
    save_json(folder/'empty_plan.json',dict(steps=count,seconds=seconds,target=expected))
    tag='empty reference '+data['stage']
    print(tag,seconds,'s',flush=True)
    pending=None
    for i,m in enumerate(plan.steps,1):
        if run.rec.hand.read_once().is_grasped:
            raise RuntimeError('reference requires empty hand')
        s.play(run,m,tag)
        obs=s.feedback(run,sensor,tag,False)
        if (np.linalg.norm(obs['delta_mm'])>1.5 or np.linalg.norm(obs['wrench'][:3])>=7
                or np.linalg.norm(obs['measured'][:3,3]-m.target[:3,3])>.0015):
            raise RuntimeError('reference motion feedback out of range')
        if i==n:
            try:
                actual=capture_static(run,folder,'empty_hover',False)
            except (OSError,s.cv2.error) as exc:
                pending=exc
    s.check_home(run)
    if pending is not None:
        raise pending
    error=(actual[:3,3]-expected[:3,3])*1000
    if (not np.linalg.norm(error)<=.7 or abs(error[2])>.3
        or not np.linalg.norm(actual[:3,:3]-expected[:3,:3])<.008):
        raise ValueError('empty hover deviates from planned center')
    imgs=frames(folder/'empty_hover')
    template=np.median(imgs,axis=0).astype(np.uint8)
    with np.load(folder/'stereo_calib.npz') as f:
        ref=dict(f)
    ref.update(camera=np.loadtxt(folder/'T_ee_cam.txt'),template=template,
               actual=actual,expected=expected,tracking_mm=error)
    audit=dict(expected=expected,actual=actual,error_mm=error)
    if data['stage']=='stop':
        ref.update(ref_rotation=alignment.frame_axes(expected)@actual[:3,:3],
                   ref_z=actual[2,3]*1000,lever=np.zeros(2))
        for side,x,y,w,h,_ in alignment.FEATURES:
            u=1280*side+x
            if template[y-h:y+h,u-w:u+w].std()<8:
                raise ValueError('weak empty reference feature')
        audit['repeatability']=alignment.near_measurement(ref,imgs,expected,actual,error)
        if np.linalg.norm(audit['repeatability']['move_mm'])>.18:
            raise ValueError('inconsistent empty reference')
    save_json(folder/'empty_hover/check.json',audit)
    return ref


def bind_stop(folder,ref):
    def current(path):
        if path!=folder:
            raise ValueError('reference outside stage')
        return ref

    def observe(reference,images,top,ee,raw):
        sample=alignment.near_measurement(reference,images,top,ee,raw)
        # A nonzero tracking error of the empty wrist is not an offset of the fixture.
        sample['empty_tracking_mm']=reference['tracking_mm'][:2]
        sample['move_mm']-=sample['empty_tracking_mm']
        # Reject before the station's optional historical second-opinion branch.
        alignment.decision([sample])
        return sample

    s.load_reference=current
    s.near_measurement=observe


def review(root,folder):
    # Optional operator review while stationary at HOME. A token is valid once.
    import secrets
    token=secrets.token_hex(12)
    target=folder/'review.txt'
    if target.exists():
        raise RuntimeError('pre-existing review')
    print('At empty HOME. Check',folder/'empty_hover','then enter review token',token,flush=True)
    deadline=time.monotonic()+180
    while time.monotonic()<deadline and not (root/'STOP').exists():
        if target.is_file():
            if target.read_text().strip()==token:
                return
            break
        time.sleep(.25)
    raise RuntimeError('empty reference not confirmed')



def pin_transfer(run,data,sensor,folder,ref):
    """Use empty-view plate corners and the shaft seen after this pickup."""
    import sliding_table_pin_near as pin
    empty=np.hsplit(ref['template'],2)
    for im,corner in zip(empty,pin.CORNERS):
        pin.match(im,im,corner,42,29,23)
    p=s.approach(data)
    tag=p.steps[0]
    holding=False
    shaft=None
    for index,step in enumerate(p.steps[1:],1):
        if bool(run.rec.hand.read_once().is_grasped)!=holding:
            raise RuntimeError('grip changed')
        s.play(run,step,tag)
        if isinstance(step,s.Jaw):
            holding=step.action=='grasp'
        obs=s.feedback(run,sensor,tag,holding)
        if isinstance(step,s.Motion) and np.linalg.norm(obs['delta_mm'])>1.5:
            raise RuntimeError('pin transfer tracking')
        if index==len(p.steps)-3:
            if not holding or abs(obs['width']-.01674)>.0006:
                raise RuntimeError('pin grip')
            capture_static(run,folder,'shaft',True)
            imgs=frames(folder/'shaft')
            shaft=np.hsplit(np.median(imgs,axis=0).astype(np.uint8),2)
            for im in imgs:
                for side,half in enumerate(np.hsplit(im,2)):
                    dy,score=pin.shaft_edges(shaft[side],half,side)
                    if not score>=.95 or not np.max(abs(dy))<=1.5:
                        raise ValueError('unstable shaft after transfer')
    if shaft is None:
        raise RuntimeError('missing shaft burst')

    def consensus(images,ee,path):
        if (path!=folder or len(images)!=3 or not np.isfinite(ee).all()
                or abs(ee[2,3]-.073)>.0003 or np.linalg.norm(ee[:3,:3]-ref['actual'][:3,:3])>.008):
            raise ValueError('invalid pin hover')
        samples=[]
        for image in images:
            if image is None or image.shape!=(720,2560,3):
                raise ValueError('missing pin image')
            views=[]
            for i,half in enumerate(np.hsplit(s.cv2.cvtColor(image,s.cv2.COLOR_BGR2GRAY),2)):
                xy=pin.CORNERS[i]
                shift,score=pin.match(empty[i],half,xy,42,29,23)
                dy,quality=pin.shaft_edges(shaft[i],half,i)
                if not quality>=.95 or not np.max(abs(dy))<=2.5:
                    raise ValueError('shaft projection changed')
                def point(pose,uv):
                    k=str(i+1)
                    ray=s.cv2.undistortPoints(np.asarray(uv,float).reshape(1,1,2),
                                              ref['K'+k],ref['D'+k]).ravel()
                    cam=pose@ref['camera']
                    rot=cam[:3,:3]
                    t=cam[:3,3]*1000
                    if i:
                        rot=rot@ref['R'].T
                        t-=rot@ref['T'].reshape(3)*1000
                    direction=rot@np.r_[ray,1.]
                    return (t+direction*((-7.-t[2])/direction[2]))[:2]
                move=point(ee,xy+shift)-point(ref['actual'],xy)-(ee[:2,3]-ref['expected'][:2,3])*1000
                views.append(dict(move=move,shaft=dy,score=score,quality=quality))
            motion=np.linalg.solve([[.66,1.],[-.55,1.]],[np.median(v['shaft']) for v in views])
            if not np.linalg.norm(motion)<=4 or not np.linalg.norm(views[0]['move']-views[1]['move'])<=.55:
                raise ValueError('inconsistent pin geometry')
            samples.append(views)
        for i in (0,1):
            edges=np.array([pair[i]['shaft'] for pair in samples])
            typical=np.median(edges,axis=0)
            if abs(edges-typical).max()>1.5 or np.ptp(typical.reshape(-1,4),axis=1).max()>1.5:
                raise ValueError('unstable pin edges')
        values=np.array([np.mean([v['move'] for v in pair],axis=0) for pair in samples])
        move=np.median(values,axis=0)
        if not np.linalg.norm(move)<=.85 or not np.linalg.norm(values-move,axis=1).max()<=.25:
            raise ValueError('pin near and high survey disagree')
        return dict(move=move,samples=samples)

    s.consensus=consensus
    return s.finish_held(run,data,sensor,p.steps[-1].target.copy())
