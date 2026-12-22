"""Camera-free execution from one registered scene. Keep force/width/position guards."""
import numpy as np
from vision import station as s,save_json
from skills import upper_only


def settled_stop(first, sample, baseline=None):
    """No movement during sampling. A persistent discrepancy remains a stop."""
    def bounded(x):
        return (x['held'] and np.linalg.norm(x['delta_mm'])<=.7
                and -.85 < x['wrench'][2] < 1.65
                and np.linalg.norm(x['wrench'][:3])<7
                and np.linalg.norm(x['wrench'][3:])<2.8
                and not s.stop_narrowing(baseline or first['width'],x['width'])
                and abs(x['width']-first['width'])<.00004)
    if not (.22 < first['delta_mm'][2] <= .25 and bounded(first)):
        return first
    rows=[first]
    for _ in range(3):
        s.sleep(.2)
        obs=sample()
        if not bounded(obs) or s.contact(obs['delta_mm'][2],obs['wrench'][2]):
            return first
        rows.append(obs)
    if (np.max(np.ptp([x['delta_mm'] for x in rows],axis=0))>.05 or
            np.ptp([x['wrench'][2] for x in rows])>.3):
        return first
    return rows[-1]


def complete(data):
    if data['stage']!='carriage':
        return s.complete(data)
    t=s.corrected_poses(data['report'])
    # Rotate the taught grip with the measured shoulder, keeping pitch and roll.
    for pose,degrees in ((t.CARRIAGE,data['carriage_yaw_deg']),
                         (t.RAIL_1,data['guide_yaw_deg']-90),
                         (t.RAIL_2,data['guide_yaw_deg']-90)):
        a=np.radians(degrees)
        c,d=np.cos(a),np.sin(a)
        pose[:3,:3]=np.array([[c,-d,0],[d,c,0],[0,0,1]])@pose[:3,:3]
    return s.assemble(first='carriage',until='carriage',t=t,start_q=s.HOME)


def carriage(run,sensor,data):
    plan=complete(data)
    holding=False
    for step in plan.steps[1:]:
        if bool(run.rec.hand.read_once().is_grasped)!=holding:
            raise RuntimeError('grip changed')
        s.play(run,step,plan.steps[0])
        if isinstance(step,s.Jaw):
            holding=step.action=='grasp'
        obs=s.feedback(run,sensor,'carriage',holding)
        err=obs['delta_mm']
        if isinstance(step,s.Motion) and (np.linalg.norm(err)>1.5 or
                (holding and step.target[2,3]<.012 and (abs(err[2])>.45 or np.linalg.norm(err[:2])>.65))):
            raise RuntimeError('carriage tracking discrepancy')
    return dict(mode='release')


def seat_stop(run,sensor,data,top,hold):
    pick,seat=s.stop_poses(data)
    q,ee=run.current()
    if (not np.allclose(top,s.above(seat,s.STOP_HOVER_MM),atol=1e-7,rtol=0)
            or abs(ee[2,3]-top[2,3])>.0007):
        raise RuntimeError('wrong hover pose')
    before=s.stop_projection(pick,hold['pose'],top,ee)
    tracking=-before['center_error_mm'][:2]
    p=s.JointPlan(q)
    center=s.stop_center_path(p,top,tracking)
    moves=p.steps.copy()
    p.steps.extend(s.stop_tail(p.q,center).steps)
    s.verify(p,s.load_driver(),start=q)
    for step in moves:
        if not run.rec.hand.read_once().is_grasped:
            raise RuntimeError('lost stop')
        s.play(run,step,run.stage)
        obs=s.feedback(run,sensor,'stop center',True)
        s.stop_hold(run,hold,obs)
        if np.linalg.norm(obs['delta_mm'])>.7 or s.contact(obs['delta_mm'][2],obs['wrench'][2]):
            raise RuntimeError('stop hover tracking or contact')
    # No image-based update. The assembly site is fixed to the initial four-post fit.
    projection=s.stop_projection(pick,hold['pose'],top,run.current()[1],registered=True)
    save_json(run.root/'stop/projection.json',projection)
    if (not np.min(projection['corner_clearance_mm'])>0
        or not np.linalg.norm(projection['center_error_mm'][:2])<=.20):
        raise RuntimeError('stop not centered; hold above posts')
    # Bind a local feedback function to the station's existing landing routine.
    # No mutation of the shared driver or other stages' contact logic.
    from types import FunctionType
    def feedback(session,reader,label,holding):
        initial=s.feedback(session,reader,label,holding)
        if label!='fit stop' or not holding:
            return initial
        def sample():
            return s.feedback(session,reader,'stationary stop recheck',True)
        result=settled_stop(initial,sample,hold['peak_width_m'])
        initial['recheck_accepted']=result is not initial
        return result
    original=s.land_verified
    land=FunctionType(original.__code__,dict(original.__globals__,feedback=feedback),
                      original.__name__,original.__defaults__,original.__closure__)
    return land(run,sensor,top,hold,pick,seat,center,np.zeros(2),before,tracking)


def upper_pin(run,sensor,data,top):
    upper_only(s)
    stage=data['stage']
    width=run.rec.hand.read_once().width
    if not abs(width-.01674)<=.0006:
        raise RuntimeError('pin grip width')
    def move(target):
        if not run.rec.hand.read_once().is_grasped:
            raise RuntimeError('lost pin')
        p=s.JointPlan(run.current()[0])
        p.line(target,.001)
        s.play(run,p.steps[0],run.stage)
        return s.feedback(run,sensor,'fit '+stage,True)
    for z in s.levels(stage):
        target=s.at_z(top,z)
        obs=move(target)
        if s.contact(obs['delta_mm'][2],obs['wrench'][2]):
            # Same vertical relief as the station. No lateral search or retries.
            move(top if z>=67.2 else s.at_z(top,z+1.))
            raise RuntimeError('pin contact, relieved and held')
        if abs(obs['width']-width)>.0003 or np.linalg.norm(obs['delta_mm'])>.7:
            raise RuntimeError('pin width or tracking changed')
    if not np.isclose(target[2,3],.043,rtol=0,atol=1e-7):
        raise RuntimeError('not at upper release')
    q=run.current()[0]
    tail=s.JointPlan(q)
    s.finish(tail,target)
    s.verify(tail,s.load_driver(),start=q)
    run.play(tail)
    s.feedback(run,sensor,'returned',False)
    return dict(mode='upper_only',release=target)


def perform(run,sensor,data):
    stage=data['stage']
    if stage=='carriage':
        return carriage(run,sensor,data)
    top,hold=s.start_stage(run,data,sensor)
    if stage=='stop':
        return seat_stop(run,sensor,data,top,hold)
    if stage in ('pin1','pin2'):
        return upper_pin(run,sensor,data,top)
    if stage=='handle':
        return s.finish_held(run,data,sensor,top)
    raise ValueError(stage)
