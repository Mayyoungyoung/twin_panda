"""Paired, non-contact right pin / upper aperture observations in millimetres."""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from pin_silhouette import fit,outline_points,load
from relative_fit import setup,burst

VIEWS=('z260','z200','z150','z120','back200')


def regression(rows):
    heights=np.array([r['ee'][2][3]*1000 for r in rows])
    if not np.allclose(heights,[260,200,150,120,200],atol=1.,rtol=0):
        raise ValueError('unexpected survey heights')
    centers=np.array([r['holes'][0]['center'] for r in rows])
    distance=heights-centers[:,2]
    xy=centers[:,:2]
    if not (np.isfinite(centers).all() and np.all(abs(centers[:,2])<9.)
            and np.linalg.norm(xy[1]-xy[-1])<.3):
        raise ValueError('aperture moved or uncertain depth')
    slope,b=np.polyfit(distance,xy,1)
    loo=[]
    for i in range(len(rows)):
        train=abs(heights-heights[i])>2.
        m,c=np.polyfit(distance[train],xy[train],1)
        loo.append(dict(index=i,error_mm=float(np.linalg.norm(m*distance[i]+c-xy[i])),
                        slope=m.tolist(),intercept=c.tolist()))
    return dict(slope=slope.tolist(),intercept=b.tolist(),withheld=loo,
                uncorrected_span_mm=np.ptp(xy,axis=0).tolist(),
                repeat_200_mm=float(np.linalg.norm(xy[1]-xy[-1])),
                max_holdout_mm=max(x['error_mm'] for x in loo))


def reference(root):
    f=root/'holes'
    run=load(f/'run.json')
    if run['status']!='complete' or run['run']!='seated_holes':
        raise ValueError('unfinished empty survey')
    last=run['start_monotonic_ns']
    cams=setup(f)
    rows=[]
    for name in VIEWS:
        d=f/name
        a,b=load(d/'state.json')
        t=load(d/'times.json')
        if not last<a['monotonic_ns']<=t[0]<t[1]<t[2]<=b['monotonic_ns']<run['end_monotonic_ns']:
            raise ValueError('capture order')
        last=b['monotonic_ns']
        rows.append(burst(d,cams))
    return dict(model=regression(rows),views=rows)


def held_frames(folder,cams):
    tips=[]
    for i in range(3):
        pair=cv2.imread(str(folder/f'pair{i}.png'))
        if pair is None or pair.shape!=(720,2560,3):
            raise ValueError('invalid stereo pair')
        edges=[outline_points(im,j) for j,im in enumerate(np.hsplit(pair,2))]
        tips.append(fit(edges,cams))
    return tips


def relative(row,tips,model):
    # Both reconstructions use the same EE transform and frame. Subtract
    # before rotation so that camera mount translation cancels exactly.
    ee=np.array(row['ee'])
    R=ee[:3,:3]
    if not (len(tips)==len(row['holes'][0]['frames'])==3 and np.linalg.norm(R[:,2]-[0,0,-1])<.0044):
        raise ValueError('need three upright observations')
    hp=np.array([h['ee_mm'] for h in row['holes'][0]['frames']])
    tp=np.array([t['tip_ee_mm'] for t in tips])
    difference=(hp-tp)@R.T
    height=-difference[:,2]
    gaps=difference[:,:2]-np.outer(height,model['slope'])
    center=np.median(gaps,axis=0)
    spread=np.max(np.linalg.norm(gaps-center,axis=1))
    slope_sensitivity=max(np.linalg.norm(np.subtract(f['slope'],model['slope'])) for f in model['withheld'])*max(height)
    axis=np.array([t['shaft_to_tip_unit'] for t in tips])@R.T
    tilt=max(np.degrees(np.arctan2(np.linalg.norm(axis[:,:2],axis=1),-axis[:,2])))
    if not (np.isfinite(gaps).all() and np.all((height>25)&(height<105))
            and spread<.25 and tilt<1.5 and np.max(np.linalg.norm(tp-np.median(tp,axis=0),axis=1))<.25):
        raise ValueError('tip visibility, tilt or stability')
    return dict(hole_minus_tip_xy_mm=center.tolist(),height_mm=float(np.median(height)),
                scatter_mm=float(spread),slope_sensitivity_mm=float(slope_sensitivity),
                tilt_deg=float(tilt),tip_ee_mm=np.median(tp,axis=0).tolist(),
                estimate_only=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    result=reference(root)
    (root/'aperture.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print(result['model'])
