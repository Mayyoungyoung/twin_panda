"""Offline CAD silhouette fit for the fixed 901 wrist stereo pair. Never drives the arm."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from handeye_fit import tf
from pin_tip_report import manifest, load


def outline_points(im,eye):
    # Keep the two sensors separate even when the pin clips at the seam.
    if im is None or im.shape!=(720,1280,3):
        raise ValueError('wrong camera dimensions')
    x0=980 if eye==0 else 0
    patch=im[:290,x0:x0+300].astype('f')
    b,g,r=cv2.split(cv2.GaussianBlur(patch,(7,7),1.5))
    mask=((b>139)&(b-r>13)).astype('uint8')
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[-2]
    contours=[c for c in contours if ((c[:,:,0].max()>=295 if eye==0 else c[:,:,0].min()<=4)
                                     and c[:,:,1].min()<180 and cv2.contourArea(c)>1200)]
    if len(contours)!=1:
        raise ValueError('missing or ambiguous shaft near stereo seam')
    points=contours[0].reshape(-1,2).astype(float)
    # Refine the coarse colour mask at the strongest local brightness gradient.
    smooth=cv2.GaussianBlur(points[:,None,:],(1,21),0)[:,0]
    tangent=np.roll(smooth,-4,axis=0)-np.roll(smooth,4,axis=0)
    normal=tangent[:,::-1]*[1.,-1.]
    normal/=np.maximum(1.e-6,np.linalg.norm(normal,axis=1,keepdims=True))
    keep=np.all((points>[9,9])&(points<[290,280]),axis=1)
    points,normal=points[keep],normal[keep]
    if len(points)<100:
        raise ValueError('short visible shaft')
    xy=points[:,None,:]+np.arange(-9,10)[None,:,None]*normal[:,None,:]
    signal=cv2.GaussianBlur(b-.35*r,(9,9),2.)
    samples=cv2.remap(signal,xy.astype('f'),None,cv2.INTER_LINEAR)
    grad=np.abs(samples[:,2:]-samples[:,:-2])
    k=np.argmax(grad,axis=1)
    use=(k>0)&(k<grad.shape[1]-1)&(grad.max(axis=1)>3.)
    j=np.flatnonzero(use)
    k=k[use]
    a,m,z=grad[j,k-1],grad[j,k],grad[j,k+1]
    sub=.5*(z-a)/np.maximum(2*m-z-a,1.e-5)
    points=points[j]+normal[j]*(k-8+sub)[:,None]
    if len(points)<94 or max(np.ptp(points,axis=0))<45:
        raise ValueError('insufficient visible shaft')
    return points[::2]+[x0,0]


def surface(v):
    # 04_pin.stl has a 1 mm terminal step, radii 2.7 and 3.3 mm.
    # Fit the outer envelope only; no assumed correspondence of contour pixels.
    axis=np.r_[v[3:]/40.,1.]
    axis/=np.linalg.norm(axis)
    u=np.cross(axis,[1,0,0])
    u/=np.linalg.norm(u)
    a=np.arange(96)*2*np.pi/96
    ring=np.outer(np.cos(a),u)+np.outer(np.sin(a),np.cross(axis,u))
    return np.vstack([v[:3]-h*axis+r*ring for h,r in ((0,2.7),(1,3.3),(46,3.3))])


def cameras(c,X):
    if not np.isfinite(X).all() or X.shape!=(4,4):
        raise ValueError('invalid hand-eye')
    left=np.linalg.inv(X)
    right=tf(c['R'],c['T'])@left
    return [(cv2.Rodrigues(T[:3,:3])[0],T[:3,3].copy()*1000,c['K'+i],c['D'+i])
            for i,T in zip('12',(left,right))]


def hull(points,cam):
    uv=cv2.projectPoints(points,*cam)[0]
    if not np.isfinite(uv).all():
        raise ValueError('invalid projection')
    return cv2.convexHull(uv.astype('f')).reshape(-1,2)


def fit(edges,cams):
    def residual(v):
        points=surface(v)
        errors=[]
        for edge,cam in zip(edges,cams):
            h=hull(points,cam)
            errors.extend(cv2.pointPolygonTest(h,tuple(pt),True) for pt in edge)
        return np.array(errors)

    def jac(v):
        # Millimetre finite differences avoid float32 contour quantization.
        return np.column_stack([(residual(v+d)-residual(v-d))/.02 for d in np.eye(5)*.01])
    res=least_squares(residual,[0,0,65,0,0],jac=jac,loss='soft_l1',f_scale=2.,
                      bounds=([-12,-12,50,-10,-10],[12,12,77,10,10]),max_nfev=70)
    tip=res.x[:3]
    axis=np.r_[res.x[3:]/40.,1.]
    axis/=np.linalg.norm(axis)
    err=np.split(abs(res.fun),[len(edges[0])])
    q90=np.array([np.percentile(e,90) for e in err])
    cond=np.linalg.cond(res.jac)
    if not (res.success and not res.active_mask.any() and max(q90)<4. and cond<120):
        raise ValueError(f'unreliable contour, p90 px {q90}, condition {cond:.1f}')
    return dict(tip_ee_mm=tip.tolist(),shaft_to_tip_unit=axis.tolist(),
                tilt_deg=float(np.rad2deg(np.arccos(axis[2]))),
                condition=float(cond),p90_px=q90.tolist())


def analyze(root, diagnostic=False):
    pre=load(root/'held/preflight.json')
    pick=np.array(pre['preview'].get('pick_ee',[]))
    if (pre['pin'] not in ('pin1','pin2') or pick.shape!=(4,4)
            or not np.allclose(pick[:3,2],[0,0,-1])
            or not np.isclose(pick[2,3],.065)):
        raise ValueError('require upright 65 mm pickup')
    for name in ('stereo_calib.npz','T_ee_cam.txt'):
        if hashlib.sha256((root/'camera'/name).read_bytes()).hexdigest()!=pre['hashes'][name]:
            raise ValueError('camera calibration changed')
    lift=load(root/'held/run.json')
    run=lift
    source='held'
    if diagnostic:
        source='diagnostic'
        run=load(root/source/'observation.json')
        feedback=load(root/'held/feedback.json')
        if not (lift['status']=='interrupted' and lift['reason']=='RuntimeError unstable grasp'
                and run['kind']=='idle_only' and run['cause']==lift['reason']
                and run['start_monotonic_ns']>lift['end_monotonic_ns']
                and feedback[-1]['held'] and feedback[-2]['held']):
            raise ValueError('require documented idle-only observation after width stop')
        reference=np.array(feedback[-1]['measured'])
        width=feedback[-1]['width']
    elif lift['status']!='complete':
        raise ValueError('interrupted lift')
    last=run['start_monotonic_ns']
    for i in range(2):
        folder=root/source/f'burst{i}'
        times=load(folder/'times.json')
        a,b=load(folder/'state.json')
        if not (len(times)==3 and last<a['monotonic_ns']<=times[0]<times[1]<times[2]
                <=b['monotonic_ns']<run['end_monotonic_ns']):
            raise ValueError('unexpected exposure times')
        last=b['monotonic_ns']
        for state in (a,b):
            ee=np.asarray(state['O_T_EE'])
            if diagnostic and not (state['held'] and abs(state['width']-width)<.0001 and
                    np.linalg.norm(ee[:3,3]-reference[:3,3])<.0003 and
                    np.max(abs(ee[:3,:3]-reference[:3,:3]))<.001):
                raise ValueError('changed grip or pose during diagnosis')
            if not (np.max(np.abs(state['dq']))<.04 and
                    np.linalg.norm(ee[:3,3]-pick[:3,3]-[0,0,.1])<.0015 and
                    np.linalg.norm(ee[:3,2]-[0,0,-1])<.0044):
                raise ValueError('unexpected held pose')
    cams=cameras(dict(np.load(root/'camera/stereo_calib.npz')),
                 np.loadtxt(root/'camera/T_ee_cam.txt'))
    rows=[]
    frames=([dict(frame=f'diagnostic/burst{i}/pair{j}.png')
             for i in range(2) for j in range(3)] if diagnostic else manifest(root))
    for row in frames:
        if diagnostic:
            row['sha256']=hashlib.sha256((root/row['frame']).read_bytes()).hexdigest()
        im=cv2.imread(str(root/row['frame']))
        if im is None or im.shape!=(720,2560,3):
            raise ValueError('missing image')
        edges=[outline_points(eye,i) for i,eye in enumerate(np.split(im,2,axis=1))]
        rows.append(dict(frame=row['frame'],sha256=row['sha256'],**fit(edges,cams)))
    tips=np.array([r['tip_ee_mm'] for r in rows])
    center=np.median(tips,axis=0)
    drift=float(np.max(np.linalg.norm(tips-center,axis=1)))
    axes=np.array([r['shaft_to_tip_unit'] for r in rows])
    angular=float(np.rad2deg(np.arccos(np.clip(np.min(axes@axes.T),-1.,1.))))
    if drift>.5 or angular>2.:
        raise ValueError('inconsistent static fit')
    return dict(pin=pre['pin'],candidate_only=True,independent_grasps=1,
                source=source,lift_status=lift['status'],reason=lift.get('reason'),
                median_tilt_deg=float(np.median([r['tilt_deg'] for r in rows])),
                median_tip_ee_mm=center.tolist(),max_static_deviation_mm=drift,
                axis_spread_deg=angular,frames=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--diagnostic',action='store_true',help='inspect separate idle images after width stop')
    args=parser.parse_args()
    root=args.root
    report=analyze(root,args.diagnostic)
    output='width_stop_diagnostic.json' if args.diagnostic else 'silhouette_candidate.json'
    (root/output).write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['pin'],report['median_tip_ee_mm'],report['max_static_deviation_mm'])
