"""Physical skill contracts for the commissioned 901 sliding table."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

PARTS = ('carriage','end_stop','pin_right','pin_left','handle')
STAGES = ('carriage','stop','pin1','pin2','handle')
PASSES = (1,2,3)
ARM_SCALE = 2.
TRAVEL_SCALE = 2*ARM_SCALE*1.6
SURVEY_JOINT = .044*3
JOINT = .022*TRAVEL_SCALE
FREE = .010*TRAVEL_SCALE
JOINT_TCP_MAX = .200
RAMP_ACCEL_MAX = 1.7
SLIDE = .005*ARM_SCALE
INSERT = .0017*ARM_SCALE
JAW = .005


def read(path):
    return Path(path).read_text(encoding='utf8')


def load(path):
    return json.loads(read(path))


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validated(root, selection):
    scene=load(root/'scene.json')
    layout=load(root/'layout.json')
    request=load(root/'request.json')
    chosen=load(selection)
    entry=chosen['entry']
    if not (scene['live'] is True and digest(scene)==layout['scene_digest']==chosen['scene_digest']
            and digest(layout)==request['explicit_layout_sha256']
            and digest(request)==chosen['request_digest']==load(root/'screen.json')['request_sha256']
            and digest(entry)==chosen['entry_digest']):
        raise ValueError('selection not bound to live scene')
    receipts=chosen['receipts']
    if len(receipts)!=2 or len(set(chosen['repeats']))!=2:
        raise ValueError('need two independent trials')
    for filename,repeat in zip(receipts,chosen['repeats']):
        path=Path(filename).resolve()
        if root.resolve() not in path.parents:
            raise ValueError('receipt outside trial')
        result=load(path)
        action=path.parents[1]
        receipt=load(action/'receipt.json')
        if not (load(action/'entry.json')==entry and result['valid'] is True
                and result['success'] is True and result['timeout'] is False
                and result['repeat']==repeat and result['runtime_sha256']==request['runtime_sha256']
                and result['plan_sha256']==entry['plan_sha256'] and result['request_sha256']==digest(request)
                and Path(receipt['result_path']).resolve()==path and receipt['verification']['accepted'] is True):
            raise ValueError('missing or mismatched acceptance')
    return entry


def map_program(entry):
    p=entry['proposal']
    if tuple(p['order'])!=PARTS or p['choices']['carriage']['transport_mode']!='held_insert':
        raise ValueError('no commissioned skill for order or transport')
    out={}
    for name,stage in zip(PARTS,STAGES):
        c=p['choices'][name]
        speed=float(c['speed'])
        if not math.isfinite(speed) or speed<=0:
            raise ValueError('invalid simulation speed')
        # The taught pickup, gripper force and contact frame are station parameters.
        # Scale arm travel while retaining the per-mode caps. Simulation depths never enter FCI.
        out[stage]=dict(part=name,simulation=c,transit_m_s=min(FREE,speed*TRAVEL_SCALE),
            contact_m_s=min(SLIDE if stage=='carriage' else INSERT,speed*ARM_SCALE),
            joint_fraction=JOINT,jaw_m_s=JAW,upper_only=stage in ('pin1','pin2'),
            actions=['initial_pose','preflight','grasp','transfer']+
                (['upper_insert','release','retreat'] if stage in ('pin1','pin2')
                 else ['align','release','retreat'])+['home'])
    return out


def upper_only(station):
    if station.UPPER_ONLY is not True:
        raise RuntimeError('pin mode invalid')
    for stage in ('pin1','pin2'):
        z=np.asarray(station.levels(stage))
        if not (len(z)>1 and np.all(np.diff(z)<0) and z[-1]==43 and z[0]<=70):
            raise RuntimeError('pin trajectory outside upper engagement')


def limit(step,station,profile):
    if not np.isfinite(step.speed) or step.speed<=0:
        raise ValueError('invalid speed')
    if isinstance(step,station.Jaw):
        if (step.action not in ('grasp','open','release') or not 0<step.width<=.08
                or not 0<=step.force<=9):
            raise ValueError('gripper contract')
        step.speed=min(step.speed,JAW)
        return
    if not isinstance(step,station.Motion) or not np.isfinite(step.points).all():
        raise ValueError('motion contract')
    # Preflight and execution may visit the same object. Always apply the
    # arm scale to its taught parameters, never to a previously scaled speed.
    if not hasattr(step,'_taught_timing'):
        step._taught_timing=(step.speed,step.linear_time)
    speed,duration=step._taught_timing
    if step.linear_time is None:
        step.speed=min(speed*TRAVEL_SCALE,JOINT)
        # The station builds straight joint segments with a 400 ms quintic
        # velocity ramp. Limit TCP translation separately from joint rates.
        if len(step.points)!=2:
            raise ValueError('unsupported joint path')
        q0,q1=step.points
        if np.array_equal(q0,q1):
            return  # No displacement, so no TCP or ramp velocity to bound.
        t=step.seconds(q0)
        if not np.isfinite(t) or t<=0:
            raise ValueError('invalid joint duration')
        v=(q1-q0)/t
        amax=np.max(np.abs(v))*1.875/.4
        peak=max(np.linalg.norm(station.kinematics(q)[1][:3]@v)
                 for q in np.linspace(q0,q1,101))
        if not np.isfinite([peak,amax]).all():
            raise ValueError('invalid joint rate estimate')
        step.speed/=max(1.,peak/JOINT_TCP_MAX,amax/RAMP_ACCEL_MAX)
        return
    if not np.isfinite(step.linear_time) or step.linear_time<0:
        raise ValueError('invalid duration')
    # Driver uses normalized speed * 1.7 m/s. Preserve any longer IK time.
    start=station.kinematics(step.points[0])[0]
    distance=np.linalg.norm(step.target[:3,3]-start[:3,3])
    # Retain the original scale near the fixture, including short probe lifts.
    travel=speed>.005 and distance>=.03 and min(start[2,3],step.target[2,3])>.025
    gain=TRAVEL_SCALE if travel else ARM_SCALE
    cap=profile['transit_m_s']*gain/TRAVEL_SCALE
    if speed<=.005:
        cap=min(cap,SLIDE)
    if speed<=.002 or (speed<=.005 and distance<.03):
        cap=min(cap,profile['contact_m_s'])
    peak=np.max(abs(np.diff(step.points,axis=0))/station.JOINT_RATES)
    step.linear_time=max(duration/gain,distance/cap,1.05*peak*(len(step.points)-1)/(.022*gain))
    step.speed=min(speed*gain,cap/1.7)


def check_survey_age(path,expected_hash,now):
    """Use the recorded survey end. Copying or extracting files cannot refresh it."""
    from datetime import datetime
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_hash:
        raise RuntimeError('survey metadata changed')
    meta=json.loads(raw)
    start=datetime.strptime(meta['start'],'%Y%m%d_%H%M%S_%f').timestamp()
    duration=(meta['end_monotonic_ns']-meta['start_monotonic_ns'])*1e-9
    if not (meta['status']=='complete' and meta['run']=='survey' and duration>0
            and 0<=now-(start+duration)<3600):
        raise RuntimeError('snapshot expired or invalid')


def verify_stop_handoff(root,scene):
    """Only the recorded stop relief, in-place release and empty return qualify."""
    arm=root/'robot'
    close=root/'closeout'
    if any(p.exists() for p in (root/'after_stop',arm/'STOP',close/'STOP',arm/'pin1',
                                 arm/'pin2',arm/'handle')):
        raise RuntimeError('handoff already used or stopped')
    progress=load(arm/'progress.json')
    obs=load(arm/'feedback.json')[-1]
    before=load(close/'before.json')
    released=load(close/'released.json')
    ret=load(close/'return/run.json')
    home=load(close/'home.json')
    meta=load(arm/'run.json')
    cmd=load(arm/'commands.json')[-1]
    if not (load(arm/'initial.json')['scene_digest']==digest(scene)
            and meta['status']=='interrupted'
            and set(progress)=={'carriage'} and progress['carriage']['mode']=='release'
            and obs['label']=='stop unload' and obs['held'] is True
            and cmd['step']==obs['step'] and cmd['action']=='line'
            and before['held'] is True and abs(before['width']-obs['width'])<.0004
            and np.allclose(before['q'],cmd['q_final'],atol=.0008,rtol=0)
            and released['held'] is False and released['width']>=before['width']+.011
            and np.allclose(before['q'],released['q'],atol=.0008,rtol=0)
            and ret['status']=='complete' and ret['run']=='released_vertical_return'
            and meta['end_monotonic_ns']<ret['start_monotonic_ns']<ret['end_monotonic_ns']
            and home['mode'].endswith('kIdle') and home['is_grasped'] is False
            and abs(home['width_mm']*.001-released['width'])<.0004
            and home['max_joint_error_rad']<.003 and home['external_torque_peak_nm']<2.8):
        raise RuntimeError('incomplete stop release or HOME evidence')


def snapshot(root,*,after_stop=False):
    """Read only metadata after initial sync. Never reopen images or camera."""
    import time
    root=Path(root)
    manifest=load(root/'sync.json')
    scene=load(root/'scene.json')
    layout=load(root/'layout.json')
    fit=load(root/'localization.json')
    obs=load(root/'observations.json')
    accepted=load(root/'geometry/layout_acceptance.json')
    if not (manifest['schema']=='twin_panda.sync.v2' and scene['schema']=='twin_panda.initial.v2'
            and manifest['live'] is scene['live'] is obs['live'] is True
            and manifest['camera_policy']==scene['camera_policy']=='initial_only'
            and manifest['scene_digest']==digest(scene)==layout['scene_digest']
            and manifest['layout_digest']==digest(layout)
            and manifest['acceptance_digest']==digest(accepted) and accepted['passed'] is True
            and scene['localization_digest']==digest(fit)
            and scene['inputs_digest']==digest(obs['files'])
            and scene['cross_calibrated'] is True and len(fit['views'])==9*len(PASSES)
            and scene['fixture']==fit['fixture']
            and set(scene['poses_base_mm_deg'])==set(PARTS)|{'guide_base','wipe_tool'}):
        raise RuntimeError('incomplete, offline or modified initial snapshot')
    check_survey_age(root/'camera/run.json',obs['files']['run.json'],time.time())
    if (root/'STOP').exists() or ((root/'robot').exists() and not after_stop):
        raise RuntimeError('snapshot already used or stopped')
    if after_stop:
        verify_stop_handoff(root,scene)
    return scene
