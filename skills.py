"""Physical skill contracts for the commissioned 901 sliding table."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

PARTS = ('carriage','end_stop','pin_right','pin_left','handle')
STAGES = ('carriage','stop','pin1','pin2','handle')
JOINT = .022
FREE = .010
SLIDE = .005
INSERT = .0017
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
        # Only reduce transit/contact speeds. Simulation depths never enter FCI.
        out[stage]=dict(part=name,simulation=c,transit_m_s=min(FREE,speed),
            contact_m_s=min(SLIDE if stage=='carriage' else INSERT,speed),
            joint_fraction=JOINT,jaw_m_s=JAW,upper_only=stage in ('pin1','pin2'),
            actions=['survey','locate','preflight','grasp','transfer']+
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
    if step.linear_time is None:
        step.speed=min(step.speed,JOINT)
        return
    if not np.isfinite(step.linear_time) or step.linear_time<0:
        raise ValueError('invalid duration')
    # Driver uses normalized speed * 1.7 m/s. Preserve any longer IK time.
    start=station.kinematics(step.points[0])[0]
    distance=np.linalg.norm(step.target[:3,3]-start[:3,3])
    cap=profile['transit_m_s']
    if step.speed<=.005:
        cap=min(cap,SLIDE)
    if step.speed<=.002 or (step.speed<=.005 and distance<.03):
        cap=min(cap,profile['contact_m_s'])
    peak=np.max(abs(np.diff(step.points,axis=0))/station.JOINT_RATES)
    step.linear_time=max(step.linear_time,distance/cap,1.05*peak*(len(step.points)-1)/JOINT)
    step.speed=min(step.speed,cap/1.7)


def check_registration(stage,data,scene,home):
    poses=scene['poses_base_mm_deg']
    key=PARTS[STAGES.index(stage)]
    if stage in ('carriage','stop'):
        delta=np.asarray(data['pickup'])-poses[key][:2]
        yaw=np.deg2rad(poses['guide_base'][2])
        target=np.asarray(poses['guide_base'][:2])-92*np.array([np.cos(yaw),np.sin(yaw)])
        if not np.linalg.norm(data['target']-target)<=1.5:
            raise ValueError('fixture moved since verification')
    else:
        measured=np.asarray(data['observations'][stage])[:,0,:2]
        original=np.asarray(scene['raw'][stage])[:,0,:2]
        delta=np.median(measured-original,axis=0)
    if not np.linalg.norm(delta)<=2:
        raise ValueError(stage+' moved since verification')
