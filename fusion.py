"""Station-specific multi-view stereo. All geometry here uses Panda base millimetres."""
from pathlib import Path
import hashlib
import numpy as np
import cv2
from vision import station, vision, schedule, route, configuration, save_json, kinematics
from registration import check_burst
from sliding_table_vision import View, TARGETS, locate, measure
from skills import digest, PASSES

TAGS={'parts':('pin1','pin2','carriage','stop'),'rail':('rail',),'handle':('handle',)}
LABELS=('pin1','pin2','carriage','stop1','stop2','rail1','rail2','handle','wipe')
CALIB=('stereo_calib.npz','T_ee_cam.txt')


def sha(path):
    if path.is_symlink():
        raise ValueError('linked input')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(camera,live):
    if camera.is_symlink():
        raise ValueError('linked camera directory')
    meta=vision.read(camera/'run.json')
    if meta['status']!='complete' or meta['run']!='survey':
        raise ValueError('incomplete survey')
    files=[*CALIB,'run.json','hand.json']
    if (camera/'views.json').is_file():
        specs=vision.read(camera/'views.json')
        if specs!=schedule() and (live or specs!=schedule(legacy=True)):
            raise ValueError('unexpected view configuration')
        names=[n for n in route() if n!='home']
        files+=['views.json']
    elif live:
        raise ValueError('full three-pass survey required')
    else:
        # Same-run diagnostic replay of a single pass, never valid for execution.
        specs={key+suffix:dict(region=key,cycle=1,side=side,cross=False)
               for key in TAGS for suffix,side in (('','left'),('2','right'))}
        names=list(specs)
    prev=meta['start_monotonic_ns']
    for name in names:
        f=camera/name
        if f.is_symlink():
            raise ValueError('linked view')
        times=check_burst(f)
        if not prev<times[0]<times[-1]<meta['end_monotonic_ns']:
            raise ValueError('out of order or stale burst')
        prev=times[-1]
        state=vision.read(f/'state.json')
        if max(np.max(np.abs(s['dq'])) for s in state)>.04:
            raise ValueError('wrist not stationary')
        if live or 'views.json' in files:
            q=configuration(specs[name])
            if any(not np.allclose(s['q'],q,atol=.005,rtol=0) or
                   not np.allclose(s['O_T_EE'],kinematics(q)[0],atol=.005,rtol=0) for s in state):
                raise ValueError(name+' pose mismatch')
        files.extend(f'{name}/{fn}' for fn in ('state.json','times.json','depth_m.npy',
                                                'pair0.png','pair1.png','pair2.png'))
    return specs,{fn:sha(camera/fn) for fn in files}


def cloud(view,stride=2):
    if view.depth is None or view.depth.shape!=(720,1280):
        raise ValueError('missing dense depth')
    y,x=np.mgrid[0:720:stride,0:1280:stride]
    z=view.depth[y,x]
    keep=np.isfinite(z)&(z>260)&(z<690)
    rays=np.array([(x[keep]-view.cx)/view.f,(y[keep]-view.cy)/view.f,np.ones(keep.sum())])
    return (view.R@(rays*z[keep])).T+view.t


def plane(points,desk):
    x,y,z=points.T
    if desk:
        region=(x>490)&(x<740)&((y<-20)|(x>644))&(z>-70)&(z<-30)
    else:
        region=(x>145)&(x<445)&(abs(y)<435)&(z>-15)&(z<24)
    # Fit the local FFS support plane; compensate depth drift only in perception.
    A=np.c_[x,y,np.ones(len(z))]
    used=region.copy()
    for tol in (6.,4.,2.8,2.,2.):
        if used.sum()<500 or np.min(np.ptp(points[used,:2],axis=0))<55:
            raise ValueError('insufficient support surface')
        coeff=np.linalg.lstsq(A[used],z[used],rcond=None)[0]
        residual=z-A@coeff
        used=region&(abs(residual)<tol)
    if (used.sum()<500 or used.sum()<region.sum()*.45 or np.linalg.norm(coeff[:2])>.085
            or not np.isfinite(coeff).all() or np.std(residual[used])>1.2):
        raise ValueError('unreliable support plane')
    return coeff,dict(coeff=coeff,inliers=int(used.sum()),rms_mm=np.std(residual[used]))


def project_feature(view,pt,coeff,height):
    uv=np.asarray(pt['image_xy'])
    rays=[]
    for i,xy in enumerate(uv):
        origin=view.t+i*view.R[:,0]*view.fb/view.f
        ray=view.point(xy,1.)-view.t
        normal=np.r_[-coeff[:2],1.]
        p=origin+ray*((height+coeff[2]-normal@origin)/(normal@ray))
        rays.append(p)
    err=np.linalg.norm(rays[0][:2]-rays[1][:2])
    raw=np.asarray(pt['xyz'])
    dz=raw[2]-coeff@np.r_[raw[:2],1.]-height
    if (not np.isfinite([err,dz]).all() or err>2.2 or abs(dz)>6.
        or min(pt.get('scores',[1.]))<.60):
        raise ValueError(f'contour, plane or stereo mismatch {err:.2f} mm, height {dz:.2f} mm')
    return np.mean(rays,axis=0)[:2],raw,err,dz


def rectangle(points,coeff,region,anchor):
    # Fit the upper rectangular shoulder of the carriage / top of the wipe tool.
    # The symmetric pin and ring have no observable yaw.
    x,y,z=points.T
    h=z-np.c_[x,y,np.ones(len(x))]@coeff
    wipe=region=='handle'
    mask=((x-anchor[0])**2+(y-anchor[1])**2<(61 if wipe else 34)**2)
    mask&=((h>55)&(h<73)) if wipe else ((h>36)&(h<75))
    xy=points[mask,:2]
    if len(xy)<200:
        raise ValueError(region+' upper body not visible')
    # Remove isolated depth speckle by connected components on a 1 mm XY grid.
    idx=np.rint(xy-anchor+70).astype(int)
    grid=np.zeros((141,141),np.uint8)
    grid[idx[:,1],idx[:,0]]=1
    _,label,stats,_=cv2.connectedComponentsWithStats(grid)
    large=1+np.argmax(stats[1:,4])
    xy=xy[label[idx[:,1],idx[:,0]]==large]
    rect=cv2.minAreaRect(xy.astype('f'))
    corners=cv2.boxPoints(rect)
    sides=np.roll(corners,-1,axis=0)-corners
    axis=sides[np.argmax(abs(sides[:,0]))]
    yaw=(np.degrees(np.arctan2(axis[1],axis[0]))+90)%180-90
    size=np.sort(rect[1])
    expected=np.array([24.,28.]) if wipe else np.array([28.,44.])
    if len(xy)<200 or np.max(abs(size-expected))>7 or abs(yaw)>20:
        raise ValueError(f'{region} footprint {size}, yaw {yaw:.2f}')
    return dict(xy=np.asarray(rect[0]),yaw_deg=yaw,size_mm=size)


def locators(view,holes,coef):
    a=holes[1]-holes[0]
    a=a/np.linalg.norm(a)
    b=np.array([-a[1],a[0]])
    rows=[]
    for i in (-1,1):
        for j in (-1,1):
            guess=holes.mean(0)+46.23*i*a+15.23*j*b
            top=np.r_[guess,coef@np.r_[guess,1.]+23.]
            uv=[]
            for side in (0,1):
                center,scale=view.project(top,side)
                x,y=np.rint(center).astype(int)
                patch=view.images[side][y-22:y+23,x-22:x+23]
                if patch.shape[:2]!=(45,45):
                    raise ValueError('locator out of view')
                score,pt,_=locate(patch,np.array([22,22]),scale,'pin1',4)
                if score<.5 or np.linalg.norm(pt-22)>12:
                    raise ValueError('locator not found')
                uv.append(pt+[x-22,y-22])
            obs=dict(image_xy=uv,xyz=view.reconstruct(*uv))
            rows.append(project_feature(view,obs,coef,23.)[0])
    return np.array(rows)


def joint_rim(profiles):
    # Keep the existing per-eye score floor. Both eyes contribute to the
    # radius choice, even if one side has a second peak on the cylinder wall.
    pairs=[(a,b) for a,b in zip(*profiles) if min(a[0],b[0])>=.60]
    if not pairs:
        raise ValueError('ambiguous stereo rim')
    return max(pairs,key=lambda pair:pair[0][0]*pair[1][0])


def common_rim(view, tag, *, joint=False):
    """Match both rectified pin caps at a shared apparent radius, independently in XY."""
    ref,h,r=TARGETS[tag]
    expected=np.r_[ref[:2,3]*1000,h]
    profiles=[]
    sizes=np.linspace(.82,1.12,15)*r*view.project(expected,0)[1]
    for i,im in enumerate(view.images):
        score,center,_=locate(im,*view.project(expected,i),tag,r)
        if score<.60:
            raise ValueError('ambiguous pin rim')
        x,y=np.rint(center).astype(int)
        n=int(np.ceil(sizes.max()))+11
        crop=im[y-n:y+n+1,x-n:x+n+1]
        if crop.shape[:2]!=(2*n+1,2*n+1):
            raise ValueError('pin rim out of view')
        gray=cv2.GaussianBlur(.65*cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).astype('f')+
                              .35*crop[:,:,0].astype('f'),(5,5),1.)
        dx=-cv2.Sobel(gray,cv2.CV_32F,1,0)/8
        dy=-cv2.Sobel(gray,cv2.CV_32F,0,1)/8
        mag=np.sqrt(dx*dx+dy*dy+2.5**2)
        m=n-6
        b,a=np.mgrid[-m:m+1,-m:m+1].astype('f')
        dist=np.hypot(a,b)
        hits=[]
        for size in sizes:
            kernel=np.exp(-.5*(dist-size)**2).astype('f')
            kernel/=kernel.sum()*np.maximum(dist,1)
            response=(cv2.matchTemplate(dx/mag,a*kernel,cv2.TM_CCORR)+
                      cv2.matchTemplate(dy/mag,b*kernel,cv2.TM_CCORR))
            _,peak,_,(u,v)=cv2.minMaxLoc(response)
            if min(u,v,12-u,12-v)<1:
                hits.append((0.,center))
                continue
            def offset(lo,hi):
                return .5*(hi-lo)/max(2*peak-hi-lo,1e-8)
            uv=np.array([x-6+u+offset(response[v,u-1],response[v,u+1]),
                         y-6+v+offset(response[v-1,u],response[v+1,u])])
            hits.append((peak,uv))
        profiles.append(hits)
    pair=joint_rim(profiles) if joint else max(zip(*profiles),key=lambda p:min(p[0][0],p[1][0]))
    uv=np.array([item[1] for item in pair])
    return [dict(image_xy=uv,xyz=view.reconstruct(*uv),scores=[p[0] for p in pair])]


def one_view(folder,spec,*,pins_only=False):
    region=spec['region']
    v=View(folder,folder/'pair0.png')
    points=cloud(v)
    coeff,surface=plane(points,region=='rail')
    frames=[v]+[View(folder,folder/f'pair{k}.png') for k in (1,2)]
    bursts,xy,omitted={},{},{}
    def accept(batch):
        checked={}
        for key,values in batch.items():
            vals=np.array(values)[:,:2]
            if vals.shape!=(3,2) or not np.isfinite(vals).all() or np.max(np.ptp(vals,axis=0))>1.5:
                raise ValueError(f'{key} unstable burst')
            checked[key]=np.median(vals,axis=0)
        xy.update(checked)
        bursts.update(batch)
    rect=None
    for tag in (('pin1','pin2') if pins_only else TAGS[region]):
        batch={}
        try:
            for frame in frames:
                hits=common_rim(frame,tag,joint=pins_only) if tag in ('pin1','pin2') else measure(frame,tag)
                for i,pt in enumerate(hits):
                    name=tag+(str(i+1) if len(hits)==2 else '')
                    h=12. if tag=='rail' else TARGETS[tag][1]
                    pair,raw,err,dz=project_feature(frame,pt,coeff,h)
                    batch.setdefault(name,[]).append(np.r_[pair,raw,err,dz])
            if tag=='carriage':
                anchor=np.median(batch[tag],axis=0)[:2]
                body=rectangle(points,coeff,region,anchor)
                if np.linalg.norm(body['xy']-anchor)>4:
                    raise ValueError('carriage post and shoulder disagree')
            accept(batch)
            if tag=='carriage':
                rect=body
        except ValueError as exc:
            omitted[tag]=str(exc)
    if 'rail1' in xy:
        # A rejected post match must not erase the independent rim observations.
        posts={}
        try:
            for k,frame in enumerate(frames):
                holes=np.array([bursts[f'rail{i}'][k][:2] for i in (1,2)])
                for i,point in enumerate(locators(frame,holes,coeff)):
                    posts.setdefault('post'+str(i),[]).append(point)
            accept(posts)
        except ValueError as exc:
            omitted['posts']=str(exc)
    if region=='handle':
        try:
            rect=rectangle(points,coeff,region,np.array([263.,-157.]))
            xy['wipe']=rect['xy']
        except ValueError as exc:
            omitted['wipe']=str(exc)
    for key in ('stop','rail'):
        if key+'1' in xy:
            axis=xy[key+'2']-xy[key+'1']
            if abs(np.linalg.norm(axis)-64)>2 or axis[int(key=='stop')]<60:
                raise ValueError('invalid hole pitch or orientation')
    ee=np.array(vision.read(folder/'state.json')[0]['O_T_EE'])
    a=np.arctan2(ee[1,0],ee[0,0])
    return dict(**spec,xy=xy,plane=surface,rectangle=rect,omitted=omitted,bursts=bursts,
                rotation=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]))



def fit(rows,live):
    # Working distance and wrist attitude differ across the three regions.
    # Estimate the common XY bias within each region from orthogonal constraints.
    from precision import offsets
    groups={region:[r for r in rows.values() if r['region']==region] for region in TAGS}
    calibrated=all(any(r['cross'] for r in group) for group in groups.values())
    if live and not calibrated:
        raise ValueError('missing orthogonal constraints')
    bias={k:offsets(group) if calibrated else np.zeros(2) for k,group in groups.items()}
    if any(not np.linalg.norm(b)<=12 for b in bias.values()):
        raise ValueError('excessive camera offset')
    xyz,quality=fuse_features(rows,bias,live,(*LABELS,*(f'post{i}' for i in range(4))))
    return xyz,dict(bias_mm=bias,solved=calibrated,quality=quality)


def fuse_features(rows,bias,live,keys):
    xyz,quality={},{}
    for key in keys:
        subset=[v for v in rows.values() if key in v['xy']]
        if not subset:
            raise ValueError('missing feature '+key)
        pts=np.array([v['xy'][key]-v['rotation']@bias[v['region']] for v in subset])
        robust=np.median(pts,axis=0)
        radii=np.linalg.norm(pts-robust,axis=1)
        drift=None
        if live:
            cycles=[]
            for k in PASSES:
                group={r['side']:p for p,r in zip(pts,subset) if r['cycle']==k}
                if len(group)<2:
                    raise ValueError(key+' has insufficient views in pass '+str(k))
                cycles.append(group)
            if sum(v['cross'] for v in subset)<2 or len(subset)<7:
                raise ValueError('insufficient independent coverage '+key)
            # Compare matched viewing directions so that a missing observation
            # cannot be mistaken for a change in the physical pose.
            drifts=[]
            for i,a in enumerate(cycles):
                for b in cycles[i+1:]:
                    common=sorted(a.keys()&b.keys())
                    if not common:
                        raise ValueError('no common view')
                    drifts.append(np.linalg.norm(np.median([a[k]-b[k] for k in common],axis=0)))
            drift=max(drifts)
            if not drift<=(1.5 if key=='wipe' else .85):
                raise ValueError(f'{key} inter-pass drift {drift:.3f} mm')
        if not radii.max()<=(3. if key=='wipe' else 2.2):
            raise ValueError(f'{key} view residual {radii.max():.3f} mm')
        # Use a median within each three-frame burst, then average only views
        # passing the robust checks. Give each pass equal weight.
        means=np.array([np.mean([p for p,r in zip(pts,subset) if r['cycle']==k],axis=0)
                        for k in sorted(set(r['cycle'] for r in subset))])
        center=means.mean(0)
        err=np.linalg.norm(pts-center,axis=1).max()
        if not err<=(3. if key=='wipe' else 2.2):
            raise ValueError(key+' fused residual exceeds the view gate')
        quality[key]=dict(views=len(pts),max_error_mm=err,median_xy_mm=robust,
                          pass_means_mm=means,inter_pass_mm=drift,corrected_mm=pts)
        xyz[key]=center
    return xyz,quality


def fixture(c):
    template=np.array([[-32,0],[32,0]]+[[i*46.23,j*15.23] for i in (-1,1) for j in (-1,1)])
    measured=np.array([c['rail1'],c['rail2']]+[c[f'post{i}'] for i in range(4)])
    center=measured.mean(0)
    u,_,vt=np.linalg.svd(template.T@(measured-center))
    R=u@vt
    errors=np.linalg.norm(template@R+center-measured,axis=1)
    if (np.linalg.det(R)<0 or R[0,0]<.98 or not np.max(errors)<=1.1
            or np.linalg.norm(measured[:2].mean(0)-measured[2:].mean(0))>.65):
        raise ValueError('fixture posts and holes disagree')
    return dict(center_mm=center,across=R[0],along=R[1],residual_mm=errors,
                yaw_deg=np.degrees(np.arctan2(*R[1,::-1])))


def rectangle_angle(rows,region):
    angles=np.array([r['rectangle']['yaw_deg'] for r in rows.values()
                     if r['region']==region and r['rectangle'] is not None])
    if not len(angles) or not np.ptp(angles)<=6.:
        raise ValueError('inconsistent body orientation '+region)
    return float(np.median(angles))


def assemble_scene(rows,live):
    c,fit_info=fit(rows,live)
    base=fixture(c)
    stop=c['stop2']-c['stop1']
    if abs(np.linalg.norm(stop)-64)>1. or stop[1]<60:
        raise ValueError('inconsistent stop')
    poses=dict(guide_base=[*(base['center_mm']+92*base['along']),base['yaw_deg']],
               end_stop=[*((c['stop1']+c['stop2'])/2),np.degrees(np.arctan2(-stop[0],stop[1]))],
               carriage=[*c['carriage'],rectangle_angle(rows,'parts')],
               wipe_tool=[*c['wipe'],rectangle_angle(rows,'handle')],
               pin_right=[*c['pin1'],0.],pin_left=[*c['pin2'],0.],handle=[*c['handle'],0.])
    if not np.isfinite(list(poses.values())).all():
        raise ValueError('nonfinite poses')
    return poses,base,fit_info


def register(dest,replay=None):
    live=replay is None
    camera=dest/'camera' if live else Path(replay)/'camera'
    specs,files=inputs(camera,live)
    rows={}
    try:
        for name,spec in specs.items():
            print('Fusing',name,flush=True)
            rows[name]=one_view(camera/name,spec)
        save_json(dest/'features.json',rows)
        # Full replays use the same geometric checks and final wrist record as
        # the real survey, but keep their own non-executable provenance.
        full='views.json' in files
        poses,base,info=assemble_scene(rows,live or full)
        hand=vision.read(camera/'hand.json')
        q=hand['q'] if full else vision.read(camera/'center/state.json')[0]['q']
        if not np.allclose(q,station.HOME,atol=.003,rtol=0) or not 0<hand['width']<=.081:
            raise ValueError('survey did not finish at empty HOME')
        save_json(dest/'localization.json',dict(views=rows,fixture=base,registration=info))
        save_json(dest/'observations.json',dict(files=files,live=live))
        report=vision.read(dest/'localization.json')
        result=dict(schema='twin_panda.initial.v2',poses_base_mm_deg=poses,
                    live=live,q=q,width=hand['width'],calibration={k:files[k] for k in CALIB},
                    inputs_digest=digest(files),localization_digest=digest(report),
                    fusion='frame median, gated view means, equal pass weights',
                    fixture=base,quality=info['quality'],handeye_bias_mm=info['bias_mm'],
                    cross_calibrated=info['solved'],camera_policy='initial_only',
                    assumptions=['Upright on the CAD support surfaces; Z constrained by CAD.',
                      'Pin, holder and ring yaw unobservable by rotational symmetry.',
                      'Holders concentric with measured pin caps.',
                      'Rectangular yaw modulo 180 degrees in the station orientation range.'])
        save_json(dest/'scene.json',result)
        print('Live snapshot' if live else 'OFFLINE ONLY',poses)
    except Exception as exc:
        save_json(dest/'rejection.json',dict(completed=list(rows),reason=str(exc)))
        raise
