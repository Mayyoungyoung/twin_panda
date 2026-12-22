"""Initial acquisition validation and conversion of a frozen scene to skill frames."""
import numpy as np
from vision import station as s, vision as v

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
        goal=s.at_z(goal,43.)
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
