"""Offline stereo reconstruction of independently localized tool landmarks.

Coordinates are raw pixels in each 1280 x 720 half, before rectification.
Input points must denote identical physical centers, not silhouette edges.
Never issues commands, writes a calibration or computes a motion target.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def reconstruct(c,X,left,right):
    uv=np.array([left,right],float)
    if (uv.shape!=(2,2,2) or not np.isfinite(uv).all() or (uv<0).any()
            or (uv>=[1280,720]).any()):
        raise ValueError('need two corresponding raw landmarks per camera')
    rays=[cv2.undistortPoints(p[:,None,:],c['K'+i],c['D'+i]).reshape(-1,2)
          for i,p in zip(('1','2'),uv)]
    P=np.c_[c['R'],np.asarray(c['T']).reshape(3)]
    h=cv2.triangulatePoints(np.eye(3,4),P,rays[0].T,rays[1].T)
    if np.min(abs(h[3]))<1e-9:
        raise ValueError('indeterminate stereo depth')
    h=h/h[3]
    err=[]
    for i,M,obs in zip(('1','2'),(np.eye(3,4),P),uv):
        p=(M@h).T
        if np.min(p[:,2])<=0:
            raise ValueError('invalid stereo depth')
        est=cv2.projectPoints(p.copy(),np.zeros(3),np.zeros(3),c['K'+i],c['D'+i])[0]
        err.extend(np.linalg.norm(obs-est[:,0,:],axis=1))
    if not np.isfinite(err).all() or max(err)>1.:
        raise ValueError('check left/right correspondence')
    tip,shaft=((X@h)[:3].T)*1000
    delta=tip-shaft
    if not (np.isfinite(delta).all() and delta[2]>5 and 30<tip[2]<100):
        raise ValueError('expected distinct shaft and tip on downward held pin')
    return dict(tip_ee_mm=tip.tolist(),shaft_to_tip_unit=(delta/np.linalg.norm(delta)).tolist(),
                max_reprojection_px=float(max(err)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='handeye session, candidate for inspection only')
    p.add_argument('landmarks',type=Path,help='JSON list of observations with left and right arrays')
    a=p.parse_args()
    X=np.array(json.loads((a.root/'candidate.json').read_text())['ee_T_left_m'])
    c=dict(np.load(a.root/'stereo_calib.npz'))
    for row in json.loads(a.landmarks.read_text()):
        print(json.dumps(reconstruct(c,X,row['left'],row['right']),allow_nan=False))
