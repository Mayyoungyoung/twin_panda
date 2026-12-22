"""Same-trial stereo measurements. No saved reference paths in scene metadata are followed."""
import numpy as np
from vision import station as s, vision as v
from repeatability import shared_shift
from sliding_table_stop_alignment import pickup_planes, refine_pick
from sliding_table_stop_fit import read_view, locator_motion


def check_burst(folder):
    times=np.asarray(v.read(folder/'times.json'))
    before,after=v.read(folder/'state.json')
    if (times.shape!=(3,) or not np.all(np.diff(times)>0)
            or not before['monotonic_ns']<=times[0]<times[-1]<=after['monotonic_ns']
            or not np.allclose(before['O_T_EE'],after['O_T_EE'],atol=.0002,rtol=0)
            or sorted(f.name for f in folder.glob('pair*.png'))!=[f'pair{i}.png' for i in range(3)]):
        raise ValueError(f'invalid stationary burst {folder}')
    return times


def validate_capture(root,folder,names):
    base=root/'camera'
    if folder.parent.parent.resolve()!=root.resolve() or folder.parent.name not in ('robot','resume_stop'):
        raise ValueError('capture outside run')
    if any(p.is_symlink() for p in (base,folder.parent,folder)):
        raise ValueError('linked survey')
    for fn in ('T_ee_cam.txt','stereo_calib.npz'):
        if (base/fn).read_bytes()!=(folder/fn).read_bytes():
            raise ValueError('calibration changed')
    survey=v.read(base/'run.json')
    for name in names:
        for path in (base/name,folder/name):
            if path.is_symlink() or any(p.is_symlink() for p in path.iterdir()):
                raise ValueError('linked view')
        t=check_burst(base/name)
        now=check_burst(folder/name)
        if not survey['start_monotonic_ns']<=t[0]<t[-1]<=survey['end_monotonic_ns']<now[0]:
            raise ValueError('view outside trial')
    return base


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


def measure(base,tag,names,dx=0.):
    return np.array([v.observe(base/n,tag,right_dx=dx) for n in names])


def relative(delta,tag):
    if (not np.isfinite(delta).all() or np.max(abs(delta[:,:,2]))>3
        or np.max(np.linalg.norm(delta[:,:,:2],axis=2))>3
        or np.max(np.linalg.norm(np.ptp(delta[:,:,:2],axis=0),axis=1))>1.1):
        raise ValueError(tag+' inconsistent with initial survey')
    return np.median(delta[:,:,:2],axis=0)


def localize_stop(root,folder,scene):
    base=validate_capture(root,folder,(*v.PAIRS,*v.RAIL))
    audit=shared_shift(base,folder)
    audit.update(anchor='camera',frames=3,raw={})
    dx=audit['shift_px']
    c=centers(scene)
    original=np.array([c['stop1'],c['stop2']])
    now,ref,changes={},{},{}
    for tag,names in v.JOBS['stop'].items():
        ref[tag]=measure(base,tag,names)
        audit['raw'][tag]=measure(folder,tag,names)
        now[tag]=measure(folder,tag,names,dx)
        changes[tag]=now[tag]-ref[tag]
        relative(changes[tag],tag)
    def posts(d):
        return np.array([read_view(d/n,False)[1] for n in v.RAIL])
    now['locators']=posts(folder)
    initial=posts(base)
    planes=v.check_plane([v.rail_plane(folder/n)-v.rail_plane(base/n) for n in v.RAIL],
                         changes['rail'][:,:,:2])
    fits=[locator_motion(xy[:,:2],a,xy[:,:2]+offset,b)
          for xy,a,offset,b in zip(ref['rail'],initial,planes,now['locators'])]
    shifts=np.array([f['shift_mm'] for f in fits])
    angles=np.array([f['yaw_rad'] for f in fits])
    if np.linalg.norm(shifts[0]-shifts[1])>.65 or np.ptp(angles)>.01 or abs(angles).max()>.01:
        raise ValueError('inconsistent locator registration')
    yaw=np.median(angles)
    co,si=np.cos(yaw),np.sin(yaw)
    axis=np.array([[co,-si],[si,co]])@(c['rail2']-c['rail'])
    c['rail']+=np.median(shifts,axis=0)
    c['rail1'],c['rail2']=c['rail']-axis,c['rail']+axis
    c['stop1'],c['stop2']=original+relative(changes['stop'],'stop')
    data=dict(stage='stop',observations=now,report=report(c),target=c['rail'],disparity=audit,
              rail_plane_delta_mm=planes,locator_fit=dict(views=fits,center_mm=c['rail'],yaw_change_rad=yaw))
    refine_pick(data,pickup_planes(folder,dx),
                dict(pickup_planes=pickup_planes(base),original_pick=original))
    data['pickup_fit']['stereo_delta_mm']=changes['stop']
    return data


def localize_carriage(root,folder,scene):
    base=validate_capture(root,folder,('parts','rail'))
    c=centers(scene)
    rows={}
    for key,names in v.JOBS['carriage'].items():
        rows[key]=measure(folder,key,names)
        delta=relative(rows[key]-measure(base,key,names),key)
        if key=='rail':
            c['rail1']+=delta[0]
            c['rail2']+=delta[1]
        c[key]+=delta.mean(0)
    return dict(stage='carriage',observations=rows,report=report(c),pickup=c['carriage'],target=c['rail'])



def upper_offset(camera,folder,tag):
    # Back-project each rim onto its own CAD plane. Comparing triangulated
    # points at different heights directly would mix in the stereo Z bias.
    from sliding_table_vision import View
    def plane(d,name,kind,z):
        values=[]
        for i in range(3):
            view=View(d/name,d/name/f'pair{i}.png')
            row=v.find(view,kind)[-1 if tag=='open2' else 0]
            if min(row['scores'])<.60:
                raise ValueError('weak rim')
            ray=view.point(row['image_xy'][0],1.)-view.t
            values.append((view.t+ray*((z-view.t[2])/ray[2]))[:2])
        if not np.ptp(values,axis=0).max()<=.6:
            raise ValueError('unstable rim')
        return np.median(values,axis=0)
    shifts=np.array([plane(folder,n,tag,-7.)-plane(camera,n,'rail',-43.) for n in v.RAIL])
    if not np.linalg.norm(shifts[0]-shifts[1])<=.65 or not np.max(np.linalg.norm(shifts,axis=1))<=1.5:
        raise ValueError('upper hole inconsistent with initial fixture')
    return shifts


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


def localize(stage,root,folder,scene):
    if stage=='stop':
        return localize_stop(root,folder,scene)
    if stage=='carriage':
        return localize_carriage(root,folder,scene)
    jobs=v.JOBS[stage]
    base=validate_capture(root,folder,(*jobs[stage],*v.RAIL))
    c=centers(scene)
    rows={tag:measure(folder,tag,names) for tag,names in jobs.items()}
    delta=relative(rows[stage]-measure(base,stage,jobs[stage]),stage)
    c[stage]+=delta[0]
    if stage=='handle':
        # Registration of the newly installed post uses the initial measured
        # carriage bias. It must remain close to the taught release location.
        for n in ('post1','post2'):
            check_burst(folder/n)
        bias=measure(base,'carriage',('parts',))[0,0,:2]-c['carriage']
        goal=s.assembly_module.carriage_goal(s.corrected_poses(report(c)))
        shifts=rows['post'][:,0,:2]-bias-goal[:2,3]*1000
        if not np.max(np.linalg.norm(shifts,axis=1))<=2 or not np.linalg.norm(np.ptp(shifts,axis=0))<=2:
            raise ValueError('post views disagree')
    else:
        tag='plate' if stage=='pin1' else 'open2'
        shifts=upper_offset(base,folder,tag)
        if stage=='pin2':
            last=np.asarray(v.read(folder.parent/'pin1/localization.json')['observations']['plate'])
            relative(rows[tag]-last[:,1:,:],tag)
    data=skill_poses(stage,c,np.median(shifts,axis=0))
    data.update(observations=rows,target_shifts_mm=shifts)
    return data
