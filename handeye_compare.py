"""Offline comparison on two fixed-board sessions. No driver or FCI access."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from handeye_fit import grid, observe, local_board, vector, project, transform, right_stripes


def load(folder,name):
    return json.loads((folder/(name+'.json')).read_text(encoding='utf8'))


def retry_view(original,retry,session):
    a,b=load(original,'state')
    c,d=load(retry,'state')
    stamps=load(original,'times')
    if not (right_stripes(original) and len(stamps)==3
            and a['monotonic_ns']<=stamps[0]<stamps[1]<stamps[2]<=b['monotonic_ns']<c['monotonic_ns']
            and session['start_monotonic_ns']<c['monotonic_ns']<d['monotonic_ns']<session['end_monotonic_ns']
            and all(np.allclose(row['O_T_EE'],c['O_T_EE'],atol=.0005,rtol=0)
                    and np.max(np.abs(row['dq']))<.04 for row in (a,b,d))):
        raise ValueError('unmatched stationary retry')
    return retry


def split_end(root):
    """Audit a camera-only interruption, its stationary retry and recorded tail."""
    if (root/'retry03').exists():
        retry,tail=root/'retry03',root/'continuation'
        a,b,c=[load(d,'run') for d in (root,retry,tail)]
        first,last=load(root/'v03','state')
        if not (a['run']=='handeye' and a['status']=='interrupted'
                and a['reason']=='ValueError missing 9 x 6 corners'
                and b['run']=='static_retry' and not (retry/'commands.json').exists()
                and c['run']=='handeye_tail' and b['status']==c['status']=='complete'
                and a['start_monotonic_ns']<first['monotonic_ns']<last['monotonic_ns']
                <a['end_monotonic_ns']<b['start_monotonic_ns']<b['end_monotonic_ns']
                <c['start_monotonic_ns']<load(tail,'commands')[0]['monotonic_ns']
                and len(load(root,'commands'))==4 and len(load(tail,'commands'))==13):
            raise ValueError('incomplete wide recovery')
        for folder in (root,retry):
            retry_view(folder/'v03',retry/'v03_retry',b)
        return c['end_monotonic_ns']
    dirs=[root,root/'retry15',root/'continuation',root/'retry_home']
    runs=[load(f,'run') for f in dirs]
    if not ([m['run'] for m in runs]==['handeye','static_retry','handeye_tail','static_retry']
            and all(m['status']=='interrupted' and m['reason']=='ValueError missing 9 x 6 corners'
                    for m in runs[::2])
            and all(m['status']=='complete' for m in runs[1::2])
            and all(a['end_monotonic_ns']<b['start_monotonic_ns'] for a,b in zip(runs,runs[1:]))
            and all(not (f/'commands.json').exists() for f in dirs[1::2])
            and len(load(root,'commands'))==16 and len(load(dirs[2],'commands'))==1):
        raise ValueError('incomplete final pose recovery')
    for i,name in [(0,'v15'),(2,'end')]:
        a,b=load(dirs[i]/name,'state')
        if not runs[i]['start_monotonic_ns']<a['monotonic_ns']<b['monotonic_ns']<runs[i]['end_monotonic_ns']:
            raise ValueError('unmatched original burst')
    return runs[-1]['end_monotonic_ns']


def views(root):
    """Preserve the interrupted session. Only accept a recorded same-pose retry."""
    meta=load(root,'run')
    if meta['run']!='handeye':
        raise ValueError('handeye session required')
    frames=[root/'start']+[root/f'v{i:02d}' for i in range(16)]+[root/'end']
    cmds=load(root,'commands')
    if meta['status']=='interrupted' and (root/'retry03').exists():
        split_end(root)
        tail=root/'continuation'
        frames[4]=root/'retry03/v03_retry'
        frames[5:]=[tail/f.name for f in frames[5:]]
        cmds+=load(tail,'commands')
    elif meta['status']=='interrupted' and (root/'retry15').exists():
        split_end(root)
        tail=root/'continuation'
        for name,original,retry,i in [('v15',root,root/'retry15',16),('end',tail,root/'retry_home',17)]:
            frames[i]=retry_view(original/name,retry/name,load(retry,'run'))
        cmds+=load(tail,'commands')
    elif meta['status']=='interrupted':
        retry=root/'static_retry1'
        tail=root/'continuation'
        a,b=load(retry,'run'),load(tail,'run')
        if not (len(cmds)==13 and a['run']=='static_retry' and b['run']=='handeye_tail'
                and a['status']==b['status']=='complete' and not (root/'v12/state.json').exists()
                and meta['end_monotonic_ns']<a['start_monotonic_ns']
                and a['end_monotonic_ns']<b['start_monotonic_ns']):
            raise ValueError('incomplete retry')
        frames[13]=retry/'v12'
        frames[14:]=[tail/f.name for f in frames[14:]]
        cmds+=load(tail,'commands')
    elif meta['status']!='complete':
        raise ValueError('unfinished session')
    if len(cmds)!=17:
        raise ValueError('missing commands')
    last=meta['start_monotonic_ns']
    for i,f in enumerate(frames):
        retry=f.with_name(f.name+'_retry')
        if retry.exists():
            frames[i]=f=retry_view(f,retry,load(f.parent,'run'))
        times=load(f,'times')
        if times[0]<=last:
            raise ValueError('out of order captures')
        last=times[-1]
        if i:
            cmd=cmds[i-1]
            e=load(f,'state')[0]
            if not (cmd['monotonic_ns']<times[0] and cmd['stage']=='handeye'
                    and np.allclose(e['q'],cmd['q_final'],atol=.005,rtol=0)
                    and np.allclose(e['O_T_EE'],cmd['measured'],atol=.002,rtol=0)):
                raise ValueError('pose changed at '+f.name)
    return frames


def extract(root):
    frames=views(root)
    e,p=map(np.array,zip(*(observe(f) for f in frames)))
    if (not np.allclose(e[0],e[-1],atol=.003,rtol=0)
            or np.max(np.linalg.norm(p[0]-p[-1],axis=-1))>3):
        raise ValueError('changed HOME view')
    np.savez(root/'observations.npz',e=e,p=p)
    return e,p


def compare(c,X,obj,E,P):
    # 0 and 17 of each session are HOME. Four validation views per session.
    trains=[list(range(1,13)),list(range(19,31))]
    held=[13,14,15,16,31,32,33,34]
    homes=[0,17,18,35]
    train=trains[0]+trains[1]
    local=np.stack([local_board(c,obj,uv) for uv in P])
    def residual(U,B,indices):
        return np.stack([project(c,np.linalg.inv(E[i]@U)@B,obj)-P[i] for i in indices])
    def fit(ids,fixed):
        init=E[ids[0]]@X@local[ids[0]]
        def unpack(x):
            return (X if fixed else transform(x[:6])),transform(x[-6:])
        x0=vector(init) if fixed else np.r_[vector(X),vector(init)]
        res=least_squares(lambda x:residual(*unpack(x),ids).ravel(),x0,
                          x_scale='jac',loss='soft_l1')
        if not res.success:
            raise ValueError('calibration did not converge')
        return unpack(res.x)
    results={}
    for name,ids in [('current',train),('centered',trains[0]),('offset',trains[1]),('joint',train)]:
        U,B=fit(ids,name=='current')
        dx=U[:3,3]-X[:3,3]
        angle=np.degrees(np.linalg.norm(vector(U@np.linalg.inv(X))[:3]))
        result=dict(ee_T_left_m=U.tolist(),base_T_board_m=B.tolist(),
                    shift_mm=float(np.linalg.norm(dx)*1000),angle_deg=float(angle))
        checks=E@U@local
        delta=(checks[:,:3,3]-B[:3,3])*1000
        err=np.linalg.norm(residual(U,B,range(len(E))),axis=-1)
        for tag,idx in [('train',ids),('held',held),('home',homes),('first',held[:4]),('second',held[4:])]:
            result[tag]=dict(rms_px=float(np.sqrt(np.mean(err[idx]**2))),
                             p95_px=float(np.percentile(err[idx],95)),
                             center_xy_rms_mm=float(np.sqrt(np.mean(np.sum(delta[idx,:2]**2,axis=1)))),
                             center_xyz_rms_mm=float(np.sqrt(np.mean(np.sum(delta[idx]**2,axis=1)))))
        result['center_delta_mm']=delta.tolist()
        result['view_rms_px']=np.sqrt(np.mean(err**2,axis=(1,2))).tolist()
        results[name]=result
        print(name,'holdout',result['held'],'home',result['home']['rms_px'],'shift',result['shift_mm'],angle)
    return dict(candidate_only=True,holdout_indices=held,home_indices=homes,models=results)


def rectification_error(c,P,ids):
    uv=[]
    for j in ('1','2'):
        pts=P[ids,int(j)-1].reshape(-1,1,2)
        rect=cv2.undistortPoints(pts,c['K'+j],c['D'+j],R=c['R'+j],P=c['P'+j])
        uv.append(rect[:,0,:])
    dy=(uv[0]-uv[1])[:,1]
    return dict(n=len(dy),signed_median_px=float(np.median(dy)),
                abs_median_px=float(np.median(abs(dy))),
                abs_p95_px=float(np.percentile(abs(dy),95)))


def refit_stereo(c,obj,P,train=None):
    if train is None:
        train=list(range(1,13))+list(range(19,31))
    fit=cv2.stereoCalibrate([obj.astype('f') for i in train],
                            [P[i,0].astype('f') for i in train],
                            [P[i,1].astype('f') for i in train],
                            c['K1'].copy(),c['D1'].copy(),c['K2'].copy(),c['D2'].copy(),
                            (1280,720),flags=cv2.CALIB_FIX_INTRINSIC,
                            criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT,100,1e-10))
    rms,K1,D1,K2,D2,R,T,essential,fundamental=fit
    R1,R2,P1,P2,Q,roi1,roi2=cv2.stereoRectify(K1,D1,K2,D2,(1280,720),R,T,
                                              flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    return dict(c,R=R,T=T,E=essential,F=fundamental,R1=R1,R2=R2,P1=P1,P2=P2,Q=Q,
                roi1=np.asarray(roi1),roi2=np.asarray(roi2),rms_stereo=np.array([rms]),
                baseline=np.array([np.linalg.norm(T)]))


def stereo_audit(a,b,c,X,obj,E,P,out):
    # Separate exploratory candidate. Never modify either input calibration.
    other=refit_stereo(c,obj,P)
    ids=out['holdout_indices']
    audit=dict(candidate_only=True,sessions=[a.name,b.name],
               old_vertical=rectification_error(c,P,ids),
               new_vertical=rectification_error(other,P,ids),
               stereo_fit_rms_px=float(other['rms_stereo'][0]),
               baseline_mm=float(1000*np.linalg.norm(other['T'])),
               models=compare(other,X,obj,E,P)['models'])
    print('Held-out rectification',audit['old_vertical'],audit['new_vertical'])
    (b/'stereo_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    np.savez(b/'stereo_candidate.npz',**other)


def analyse_pair(a,b):
    if a.resolve()==b.resolve():
        raise ValueError('two different sessions required')
    if load(a,'run')['end_monotonic_ns']>=load(b,'run')['start_monotonic_ns']:
        raise ValueError('expected chronological recordings on the same host')
    if any((a/f).read_bytes()!=(b/f).read_bytes() for f in ('T_ee_cam.txt','stereo_calib.npz','gauges.json')):
        raise ValueError('calibration or gauges differ')
    c=dict(np.load(a/'stereo_calib.npz'))
    X=np.loadtxt(a/'T_ee_cam.txt')
    obj=grid(*load(a,'gauges'))
    first,second=extract(a),extract(b)
    E,P=[np.concatenate(k) for k in zip(first,second)]
    if max(np.max(np.linalg.norm(P[i]-P[0],axis=-1)) for i in (17,18,35))>3:
        raise ValueError('check board stability between sessions')
    out=compare(c,X,obj,E,P)
    out['sessions']=[a.name,b.name]
    (b/'comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    stereo_audit(a,b,c,X,obj,E,P,out)
    # Keep a separate uninstalled candidate for offline tooling.
    (b/'joint_candidate.json').write_text(json.dumps(dict(candidate_only=True,**out['models']['joint']),
                                                       indent=2,allow_nan=False))


if __name__=='__main__':
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('centered',type=Path)
    parser.add_argument('offset',type=Path)
    args=parser.parse_args()
    analyse_pair(args.centered,args.offset)
