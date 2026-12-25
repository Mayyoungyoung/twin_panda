"""Offline measurement of the actual upper square aperture in raw stereo pairs."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from pin_silhouette import cameras,load


def project(cam,p):
    return cv2.projectPoints(np.ascontiguousarray(p,dtype=float).reshape(-1,3),*cam)[0][:,0]


def rim(image,center,scale,eye,*,edge_points=False):
    # Matched outward gradients along all four sides. Use the rim, not the
    # shadow at the bottom of the hole. Work in the original raw sensor image.
    x,y=np.rint(center).astype(int)
    r=4*scale
    h=int(np.ceil(r+13*scale+7))
    u,v=max(x-h,0),max(y-h,0)
    patch=image[v:y+h,u:x+h]
    if min(patch.shape[:2])<4*r:
        raise ValueError('clipped square')
    g=cv2.GaussianBlur(patch[:,:,0].astype('f'),(7,7),1.3)
    dx,dy=[cv2.Sobel(g,cv2.CV_32F,a,b)/8 for a,b in [(1,0),(0,1)]]
    mag=np.sqrt(dx*dx+dy*dy+4.)
    m=int(np.ceil(r*1.15))+3
    b,a=np.mgrid[-m:m+1,-m:m+1].astype('f')
    a,b=a+.06*b,b-.06*a
    best=(-1,None)
    for size in r*np.linspace(.84,1.07,8):
        w=np.exp(-.5*((np.maximum(abs(a),abs(b))-size)/1.35)**2)
        w/=w.sum()
        response=(cv2.matchTemplate(dx/mag,w*np.sign(a)*(abs(a)>abs(b)),cv2.TM_CCORR)+
                  cv2.matchTemplate(dy/mag,w*np.sign(b)*(abs(b)>abs(a)),cv2.TM_CCORR))
        _,score,_,(i,j)=cv2.minMaxLoc(response)
        if score>best[0]:
            best=score,np.array([i+m,j+m])
    if best[0]<.47:
        raise ValueError(f'weak square match {best[0]:.2f}')
    p=best[1]
    # At this oblique angle the inner wall shades the far side, especially
    # in the right sensor. Use the near lip in each eye and the CAD half-span.
    edges=[]
    points=[]
    for normal in [[1,.06],[-1,-.06],[-.06,1],[.06,-1]]:
        n=np.asarray(normal)
        t=np.array([-n[1],n[0]])
        offsets=np.linspace(-.62*r,.62*r,19)
        origin=p+np.outer(offsets,t)
        if eye==1 and n[0]==-1:
            edges.append(None)
            points.append(None)
            continue
        search=np.arange(-int(r*.5),int(r*.5)+1)
        pts=origin[:,None,:]+np.outer(search+r,n)[None,:,:]
        z=cv2.remap(g,pts.astype('f'),None,cv2.INTER_LINEAR)
        grad=z[:,2:]-z[:,:-2]
        k=np.argmax(grad,axis=1)
        ok=(k>0)&(k<grad.shape[1]-1)&(grad.max(axis=1)>2.)
        ii=np.flatnonzero(ok)
        k=k[ok]
        if len(ii)<10:
            raise ValueError('missing rim edge')
        a0,b0,c0=grad[ii,k-1],grad[ii,k],grad[ii,k+1]
        refined=search[k+1]+.5*(c0-a0)/np.maximum(2*b0-c0-a0,1.e-5)
        edges.append(r+np.median(refined))
        if edge_points:
            points.append(np.median(origin[ii]+np.outer(r+refined,n),axis=0)+[u,v])
    right,left,bottom,top=edges
    size=np.array(([left+right] if eye==0 else [])+[top+bottom])/scale
    if not np.all((size>6.4)&(size<9.1)):
        raise ValueError(f'inconsistent aperture width {size}')
    if edge_points:
        return [points[1-eye],points[2],points[3]]
    du=right-r if eye else r-left
    uv=p+[u,v]+np.linalg.solve([[1,.06],[-.06,1]],[du,(bottom-top)/2])
    return uv,best[0],size


def observe(pair,cams,ee,index,*,edge_points=False):
    if pair is None or pair.shape!=(720,2560,3):
        raise ValueError('missing raw stereo')
    prior=np.array([536.+64*index,15.,1.])
    R=ee[:3,:3]
    xyz=ee[:3,3]*1000
    seed=R.T@(prior-xyz)
    hits=[]
    for eye,(im,cam) in enumerate(zip(np.hsplit(pair,2),cams)):
        uv=project(cam,[seed,seed+[1.,0,0]])
        hits.append(rim(im,uv[0],np.linalg.norm(uv[1]-uv[0]),eye,edge_points=edge_points))
    if edge_points:
        return np.array(hits)
    def err(p):
        return np.concatenate([project(cam,[p])[0]-hit[0] for cam,hit in zip(cams,hits)])
    sol=least_squares(err,seed)
    world=R@sol.x+xyz
    if not (sol.success and abs(sol.fun).max()<2.2 and np.linalg.norm(world-prior)<13):
        raise ValueError(f'stereo or workspace discrepancy {world}, {sol.fun}')
    return dict(base_mm=world.tolist(),ee_mm=sol.x.tolist(),residual_px=sol.fun.tolist(),
                pixels=[h[0].tolist() for h in hits],widths_mm=[h[2].tolist() for h in hits],
                scores=[h[1] for h in hits])


def burst(folder,cams):
    states=load(folder/'state.json')
    ee=np.array(states[0]['O_T_EE'])
    if (len(states)!=2 or not np.allclose(ee,states[-1]['O_T_EE'],atol=.0002,rtol=0)
            or any(np.max(np.abs(row['dq']))>=.04 for row in states)):
        raise ValueError('nonstationary camera')
    frames=[cv2.imread(str(folder/f'pair{i}.png')) for i in range(3)]
    holes=[]
    for i in range(2):
        rows=[observe(pair,cams,ee,i) for pair in frames]
        x=np.array([r['base_mm'] for r in rows])
        if np.max(np.ptp(x,axis=0))>.45:
            raise ValueError('unsteady aperture')
        holes.append(dict(center=np.median(x,axis=0).tolist(),frames=rows))
    pitch=np.linalg.norm(np.subtract(holes[1]['center'],holes[0]['center']))
    if abs(pitch-64)>.85:
        raise ValueError(f'CAD pitch {pitch}')
    return dict(ee=ee.tolist(),holes=holes,pitch_mm=pitch)


def setup(root):
    return cameras(dict(np.load(root/'stereo_calib.npz')),np.loadtxt(root/'T_ee_cam.txt'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    folder=p.parse_args().root/'holes'
    cams=setup(folder)
    for name in ('z260','z200','z150','z120','back200'):
        row=burst(folder/name,cams)
        print(name,row['pitch_mm'],row['holes'][0]['center'])
