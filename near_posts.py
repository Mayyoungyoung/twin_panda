"""Estimate the guide datum using visible outer arcs of four locator tops."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from near_fit import NEAR, STACK, load, setup, measure
from relative_fit import project

POST_HEIGHT = 5.+18.
ANGLE = np.arange(80)*2*np.pi/80
RING = np.column_stack([4*np.cos(ANGLE),4*np.sin(ANGLE),np.zeros(len(ANGLE))])


def circles(pose,eye,ee,cam):
    x,y,z,yaw = pose
    u = np.array([np.cos(yaw),np.sin(yaw),0.])
    v = np.array([-u[1],u[0],0.])
    mid = np.array([x,y,z])+(2*eye-1)*15.23*v
    c = mid+np.outer([-46.23,46.23],u)
    points = (c[:,None]+RING-ee[:3,3]*1000)@ee[:3,:3]
    return project(cam,points).reshape(2,-1,2)


def sample(image,uv):
    n = uv-uv.mean(0)
    n /= np.linalg.norm(n,axis=1,keepdims=True)
    rays = uv[:,None,:]+np.arange(-12,13)[None,:,None]*n[:,None,:]
    profile = cv2.remap(image,rays.astype('f'),None,cv2.INTER_LINEAR)
    d = profile[:,:-4]-profile[:,4:]
    k = d.argmax(1)
    ii = np.flatnonzero((k>1)&(k<19)&(d.max(1)>4.)&
                        (profile[:,:6].mean(1)-profile[:,-5:].mean(1)>5.))
    if len(ii)<18 or np.linalg.svd(n[ii],compute_uv=False)[-1]<1.5:
        raise ValueError('insufficient visible arc')
    k = k[ii]
    a,b,c = d[ii,k-1],d[ii,k],d[ii,k+1]
    delta = k-10+.5*(c-a)/np.maximum(2*b-a-c,1e-5)
    return ii,n[ii],uv[ii]+n[ii]*delta[:,None]


def post_fit(rows,seed):
    def error(pose):
        parts=[]
        for ee,eye,cam,edges in rows:
            for uv,(idx,n,pts) in zip(circles(pose,eye,ee,cam),edges):
                parts.append(((uv[idx]-pts)*n).sum(1))
        return np.concatenate(parts)
    out=least_squares(error,seed,loss='soft_l1',f_scale=1.,x_scale='jac')
    if not out.success or not np.isfinite(out.x).all() or np.linalg.norm(out.x[:3]-seed[:3])>6:
        raise ValueError('post geometry mismatch')
    return out.x,float(np.percentile(abs(out.fun),90))


def check(root,holes):
    folder=root/'holes'
    cams=setup(folder)
    mid=np.mean(holes['centers_mm'],axis=0)
    seed=np.r_[mid+[0,0,POST_HEIGHT-STACK],np.deg2rad(holes['yaw_deg'])]
    rows,views=[],[]
    for name,level,_ in NEAR:
        path=folder/name
        ee=np.array(load(path/'state.json')[0]['O_T_EE'])
        imgs=[cv2.imread(str(path/f'pair{i}.png'),0) for i in range(3)]
        im=cv2.GaussianBlur(np.median(imgs,axis=0).astype('f'),(5,5),1.)
        for side,(image,cam) in enumerate(zip(np.hsplit(im,2),cams)):
            uv=circles(seed,side,ee,cam)
            edges=[sample(image,ring) for ring in uv]
            rows.append((ee,side,cam,edges))
        x,p90=post_fit(rows[-2:],seed)
        views.append(dict(name=name,post_top_z_mm=float(x[2]),edge_p90_px=p90,
                          rim_from_posts_mm=float(x[2]+STACK-POST_HEIGHT)))
    # Same three primary distances as the rim fit.
    use=[r for i,r in enumerate(rows) if NEAR[i//2][0] in ('z150','z175','z200')]
    p,p90=post_fit(use,seed)
    bottom=float(p[2]-POST_HEIGHT)
    cad=measure(root,bottom)
    cad['datum_source']='stereo_locator_tops_and_CAD'
    cad['post_views']=views
    cad['post_fit_p90_px']=p90
    cad['plate_minus_guide_xy_mm']=(mid[:2]-p[:2]).tolist()
    cad['plate_minus_guide_yaw_deg']=float(np.degrees(seed[3]-p[3]))
    cad['post_z_range_mm']=float(np.ptp([r['post_top_z_mm'] for r in views]))
    cad['z_consistent']=bool(cad['z_consistent'] and cad['post_z_range_mm']<.5 and
                             max([p90]+[r['edge_p90_px'] for r in views])<4.)
    return cad


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    root=ap.parse_args().root
    data=check(root,measure(root))
    with (root/'posts.json').open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,allow_nan=False)
    print({k:v for k,v in data.items() if k not in ('views','calibration','sha256')})
