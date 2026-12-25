"""Initial acquisition validation and conversion of a frozen scene to skill frames."""
import numpy as np
from vision import station as s, vision as v

# Base-frame EE height for the two identical supply holders. The midpoint
# of the printed head is not itself the commanded EE or fingertip height.
PIN_PICK_Z_MM = 65.


def vertical_pin_pose(pose):
    """Preserve horizontal finger closing direction (+Y); point EE +Z down."""
    out=np.array(pose,dtype=float,copy=True)
    if (out.shape!=(4,4) or not np.isfinite(out).all() or out[2,2]>-.98
            or not np.allclose(out[:3,:3].T@out[:3,:3],np.eye(3),atol=1e-5)
            or np.linalg.det(out[:3,:3])<.99):
        raise ValueError('invalid downward pin pose')
    a,b=out[:2,1]/np.linalg.norm(out[:2,1])
    out[:3,:3]=[[-b,a,0],[a,b,0],[0,0,-1]]
    return out


def pin_pick_pose(pose):
    out=vertical_pin_pose(pose)
    out[2,3]=PIN_PICK_Z_MM*.001
    return out


def check_burst(folder):
    times=np.asarray(v.read(folder/'times.json'))
    before,after=v.read(folder/'state.json')
    if (times.shape!=(3,) or not np.all(np.diff(times)>0)
            or not before['monotonic_ns']<=times[0]<times[-1]<=after['monotonic_ns']
            or not np.allclose(before['O_T_EE'],after['O_T_EE'],atol=.0002,rtol=0)
            or sorted(f.name for f in folder.glob('pair*.png'))!=[f'pair{i}.png' for i in range(3)]):
        raise ValueError(f'invalid stationary burst {folder}')
    return times


def centers(scene):
    p=scene['poses_base_mm_deg']
    c={k:np.array(p[tag][:2],float) for k,tag in [('carriage','carriage'),('stop','end_stop'),
        ('pin1','pin_right'),('pin2','pin_left'),('handle','handle')]}
    def unit(a):
        return np.array([np.cos(np.radians(a)),np.sin(np.radians(a))])
    yaw=p['guide_base'][2]
    c['rail']=np.array(p['guide_base'][:2])-92*unit(yaw)
    for key,a in [('rail',yaw-90),('stop',p['end_stop'][2]+90)]:
        c[key+'1'],c[key+'2']=c[key]-32*unit(a),c[key]+32*unit(a)
    return c


def report(c):
    return dict(schema='sliding_table_xy_v1',centers_mm=c,rail_drop_mm=43.,
                align_stop_grip_to_holes=True)


def skill_poses(stage,c,offset):
    t=s.corrected_poses(report(c))
    if stage=='handle':
        pick,goal=t.HANDLE,s.assembly_module.handle_goal(t)
    else:
        i=int(stage[-1])
        pick=getattr(t,'PIN_'+str(i))
        _,goal=s.assembly_module.pin_goals(i-1,pick,getattr(t,f'PIN_{i}_PLACE'))
        # Resolve the original hole reference before changing the grip.
        # The old orientation correction depends on the original pick tilt.
        pick=pin_pick_pose(pick)
        goal=s.at_z(vertical_pin_pose(goal),43.)
    goal[:2,3]+=offset*.001
    return dict(stage=stage,pick=pick,goal=goal,pickup=pick[:2,3]*1000,
                target=goal[:2,3]*1000,alternatives=[])



def stage_data(scene):
    c=centers(scene)
    pose=scene['poses_base_mm_deg']
    fixture=scene['fixture']
    if (not np.allclose(c['rail'],fixture['center_mm'],atol=.001,rtol=0)
        or not np.max(fixture['residual_mm'])<=1.1
        or not abs(pose['carriage'][2])<8 or not abs(pose['guide_base'][2]-90)<5
        or not abs(pose['end_stop'][2])<8):
        raise ValueError('outside the commissioned installation geometry')
    steps={}
    for key in ('carriage','stop'):
        steps[key]=dict(stage=key,report=report(c),pickup=c[key],target=c['rail'],
                        locator_fit=fixture,carriage_yaw_deg=pose['carriage'][2],
                        guide_yaw_deg=pose['guide_base'][2])
    for key in ('pin1','pin2','handle'):
        steps[key]=skill_poses(key,c,np.zeros(2))
    return steps
