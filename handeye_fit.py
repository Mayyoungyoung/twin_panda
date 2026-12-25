"""TwinPanda fixed 10x7 board. Passive stereo hand-eye fit, never installs a transform."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Coordinates in metres. Each gauge spans 100/18 pitches on its own axis,
# including on the precompensated page. Use the final paper readings once.
def grid(width=100., height=100., outer=False):
    if not (95 <= width <= 102 and 95 <= height <= 102):
        raise ValueError('check print scale in both axes')
    x,y=np.meshgrid([-5,5] if outer else np.arange(-4,5),
                    [-3.5,3.5] if outer else np.arange(-2.5,3))
    return np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]*[.018*width/100,.018*height/100,1]


def tf(R,t):
    m=np.eye(4)
    m[:3,:3]=R
    m[:3,3]=np.ravel(t)
    return m


def transform(x):
    return tf(Rotation.from_rotvec(x[:3]).as_matrix(),x[3:6])


def vector(m):
    return np.r_[Rotation.from_matrix(m[:3,:3]).as_rotvec(),m[:3,3]]


def corners(gray):
    found,p=cv2.findChessboardCornersSB(gray,(9,6))
    if not found:
        raise ValueError('missing 9 x 6 corners')
    p=p.reshape(6,9,2).astype(float)
    # For an even x odd pattern the two ends have opposite colors.
    # Canonical start is next to the printed black upper-left square.
    def patch(a):
        x,y=np.rint(2*a[0,0]-.5*(a[0,1]+a[1,0])).astype(int)
        if not (4<=x<gray.shape[1]-4 and 4<=y<gray.shape[0]-4):
            raise ValueError('board clipped')
        return np.median(gray[y-3:y+4,x-3:x+4])
    contrast=patch(p[::-1,::-1])-patch(p)
    if abs(contrast)<45:
        raise ValueError('ambiguous corner colors')
    if contrast<0:
        p=p[::-1,::-1]
    if np.cross(p[0,1]-p[0,0],p[1,0]-p[0,0])<=0:
        raise ValueError('mirrored corner order')
    return p.reshape(-1,2).copy()


def right_stripes(folder):
    """Only classify a near row-invariant right stream with a live left eye."""
    for i in range(3):
        im=cv2.imread(str(folder/f'pair{i}.png'),0)
        if im is None or im.shape!=(720,2560):
            return False
        left,right=np.hsplit(im.astype('f'),2)
        row=np.mean(abs(np.diff(right,axis=0)))
        if not (np.mean(abs(np.diff(left,axis=0)))>.5 and row<.3
                and np.mean(abs(np.diff(right,axis=1)))>max(1.,80*row)):
            return False
    return True


def observe(folder):
    states=json.loads((folder/'state.json').read_text())
    times=json.loads((folder/'times.json').read_text())
    a,b=states
    if not (len(times)==3 and a['monotonic_ns']<=times[0]<times[1]<times[2]<=b['monotonic_ns']
            and np.allclose(a['O_T_EE'],b['O_T_EE'],atol=.0002,rtol=0)
            and np.max(np.abs([a['dq'],b['dq']]))<.04):
        raise ValueError('moving wrist or inconsistent capture times')
    frames=[]
    for i in range(3):
        im=cv2.imread(str(folder/f'pair{i}.png'),0)
        if im is None or im.shape!=(720,2560):
            raise ValueError('expected 2560 x 720 stereo frame')
        frames.append([corners(g) for g in np.hsplit(im,2)])
    uv=np.median(frames,axis=0)
    if np.max(np.linalg.norm(frames-uv,axis=-1))>1.2 or np.any(uv[0,:,0]<=uv[1,:,0]):
        raise ValueError('unstable corners or stereo direction')
    return np.array(a['O_T_EE']),uv


def project(c,m,obj):
    r2=tf(c['R'],c['T'])@m
    out=[]
    for i,T in enumerate((m,r2),1):
        if np.min(obj@T[2,:3]+T[2,3])<.1:
            raise ValueError('board behind camera')
        pts=cv2.projectPoints(obj,cv2.Rodrigues(T[:3,:3])[0],T[:3,3].copy(),
                              c['K'+str(i)],c['D'+str(i)])[0]
        out.append(pts.reshape(-1,2))
    return np.asarray(out)


def local_board(c,obj,uv):
    ok,r,t=cv2.solvePnP(obj,uv[0],c['K1'],c['D1'])
    if not ok:
        raise ValueError('board pose unavailable')
    fit=least_squares(lambda x:(project(c,transform(x),obj)-uv).ravel(),
                      np.r_[r.ravel(),t.ravel()],loss='soft_l1')
    if not fit.success or np.sqrt(np.mean(fit.fun**2))>1.5:
        raise ValueError('poor stereo board fit')
    return transform(fit.x)


def solve(c,prior,obj,rows):
    # base_T_ee @ ee_T_left @ left_T_board = base_T_board.
    # Reserve the last four different views. Do not train on either HOME check.
    if len(rows)!=16 or not .11<np.linalg.norm(c['T'])<.13:
        raise ValueError('expected 16 views and STYT extrinsics in metres')
    train=rows[:12]
    axes=np.array([vector(e@np.linalg.inv(train[0][0]))[:3] for e,_ in train])
    if np.linalg.svd(axes,compute_uv=False)[1]<.25:
        raise ValueError('insufficient independent rotation axes')
    first=train[0][0]@prior@local_board(c,obj,train[0][1])
    def residual(x,data):
        X=transform(x[:6])
        B=transform(x[6:])
        return np.stack([project(c,np.linalg.inv(e@X)@B,obj)-uv for e,uv in data])
    x0=np.r_[vector(prior),vector(first)]
    result=least_squares(lambda x:residual(x,train).ravel(),x0,loss='soft_l1',x_scale='jac')
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('no reliable convergence')
    X,B=transform(result.x[:6]),transform(result.x[6:])
    errors=np.linalg.norm(residual(result.x,rows),axis=-1)
    deviations=[]
    for e,uv in rows[12:]:
        check=e@X@local_board(c,obj,uv)
        diff=check[:3,3]-B[:3,3]
        deviations.append(dict(delta_mm=(1000*diff).tolist(),
                               rotation_deg=float(np.degrees(np.linalg.norm(vector(np.linalg.inv(B)@check)[:3])))))
    return dict(candidate_only=True,ee_T_left_m=X.tolist(),base_T_board_m=B.tolist(),
                train_rms_px=float(np.sqrt(np.mean(errors[:12]**2))),
                holdout_rms_px=float(np.sqrt(np.mean(errors[12:]**2))),
                holdout_p95_px=float(np.percentile(errors[12:],95)),
                holdout_board=deviations,view_rms_px=np.sqrt(np.mean(errors**2,axis=(1,2))).tolist())


def analyse(root):
    run=json.loads((root/'run.json').read_text())
    if run['run']!='handeye' or run['status']!='complete':
        raise ValueError('complete handeye session required')
    scale=json.loads((root/'gauges.json').read_text())
    c=dict(np.load(root/'stereo_calib.npz'))
    prior=np.loadtxt(root/'T_ee_cam.txt')
    a,p=observe(root/'start')
    b,q=observe(root/'end')
    if np.max(np.linalg.norm(p-q,axis=-1))>3 or not np.allclose(a,b,atol=.003,rtol=0):
        raise ValueError('HOME view changed during calibration')
    rows=[observe(root/f'v{i:02d}') for i in range(16)]
    out=solve(c,prior,grid(*scale),rows)
    out['gauges_mm']=scale
    (root/'candidate.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    cv2.setNumThreads(1)
    analyse(parser.parse_args().root)
