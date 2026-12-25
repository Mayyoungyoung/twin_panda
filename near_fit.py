"""Raw stereo, horizontal seated plate. Offline only. All reported lengths in mm."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from cad_aperture import centers, residual, solve, digest
from relative_fit import burst, observe, setup, load
from station_calibration import ACTIVE, hashes

NEAR = (('z200',200,20),('z175',175,20),('minus',175,14),('plus',175,26),
        ('center',175,20),('z150',150,20),('back200',200,20))
STACK = 12. + 36.  # guide underside to stop rim, NOT the raised boss


def fixed_height(obs, cams, seed, z):
    def unpack(x):
        return np.array([x[0], x[1], z, x[2]])
    fit = least_squares(lambda x: residual(unpack(x), obs, cams), seed[[0,1,3]],
                        loss='soft_l1', f_scale=1., x_scale='jac')
    pose = unpack(fit.x)
    if not (fit.success and np.isfinite(pose).all() and abs(pose[3]) < .15
            and np.linalg.norm(pose[:3]-[536,15,1]) < 13):
        raise ValueError('CAD plane outside fixture')
    return pose, float(np.percentile(abs(fit.fun),95))


def read_view(folder, cams):
    raw = burst(folder, cams)
    ee = np.array(raw['ee'])
    frames = []
    for k in range(3):
        pair = cv2.imread(str(folder/f'pair{k}.png'))
        frames.append([observe(pair,cams,ee,h,edge_points=True) for h in (0,1)])
    return (ee, np.median(frames,axis=0)), raw['pitch_mm']


def combine(obs, cams, guide_bottom=None):
    if len(obs) != len(NEAR):
        raise ValueError('incomplete near survey')
    seed = np.array([536.,15.,1.,0.])
    levels = np.array([v[1] for v in NEAR])
    def train(mask):
        # Keep one centre exposure at each distance in the primary fit.
        # The two displaced views and both repeats remain independent checks.
        selected = [item for item,keep in zip(obs,mask) if keep]
        free, err = solve(selected,cams,seed)
        z = guide_bottom+STACK if guide_bottom is not None else free[2]
        pose, p95 = fixed_height(selected,cams,free,z)
        return pose,p95,free,err
    primary = np.array([n in ('z200','z175','z150') for n,_,_ in NEAR])
    joint,p95,free,free95 = train(primary)
    held = {level:train(primary & (levels!=level))[0] for level in set(levels)}
    rows = []
    for (name,level,_), item in zip(NEAR,obs):
        x,unfixed = solve([item],cams,seed)
        single,err = fixed_height([item],cams,x,joint[2])
        check = held[level]
        # If no datum is available, leave-out training also has to infer Z.
        independent = x if guide_bottom is None else single
        delta = centers(check)-centers(independent)
        rows.append(dict(view=name,free_z_mm=float(x[2]),free_p95_px=unfixed,
                         centers_mm=centers(single).tolist(),edge_p95_px=err,
                         held_xy_mm=np.linalg.norm(delta[:,:2],axis=1).tolist()))
    worst = np.max([r['held_xy_mm'] for r in rows],axis=0)
    repeat = np.linalg.norm(np.subtract(rows[0]['centers_mm'],rows[-1]['centers_mm'])[:,:2],axis=1)
    xy_ok = bool(np.max(worst)<.5 and np.max(repeat)<.5 and
                 max([p95]+[r['edge_p95_px'] for r in rows])<4.)
    return dict(centers_mm=centers(joint).tolist(),yaw_deg=float(np.rad2deg(joint[3])),
                guide_bottom_input_mm=guide_bottom,stack_mm=STACK,
                implied_guide_bottom_mm=float(free[2]-STACK),
                datum_source='stereo_only' if guide_bottom is None else 'supplied_guide_underside',
                free_z_mm=float(free[2]),cad_minus_free_z_mm=float(joint[2]-free[2]),
                free_edge_p95_px=free95,edge_p95_px=p95,views=rows,
                max_held_xy_mm=worst.tolist(),repeat_xy_mm=repeat.tolist(),
                xy_consistent=xy_ok,absolute_accuracy_verified=False,
                z_consistent=bool(guide_bottom is not None and abs(joint[2]-free[2])<.5),
                insertion_authorized=False)


def measure(root,guide_bottom=None):
    folder = root/'holes'
    run = load(folder/'run.json')
    if (run['status']!='complete' or run['run']!='seated_holes'
            or hashes(folder,flat=True)!=ACTIVE):
        raise ValueError('need completed near survey and active calibration')
    cams = setup(folder)
    obs, pitch, files = [], [], {}
    last = run['start_monotonic_ns']
    for name,z,y in NEAR:
        f = folder/name
        a,b = load(f/'state.json')
        times = load(f/'times.json')
        if not (len(times)==3 and last<a['monotonic_ns']<=times[0]<times[1]<times[2]
                <=b['monotonic_ns']<run['end_monotonic_ns']):
            raise ValueError('out of sequence '+name)
        last = b['monotonic_ns']
        for filename in ['state.json','times.json','pair0.png','pair1.png','pair2.png']:
            files[name+'/'+filename] = digest(f/filename)
        item,d = read_view(f,cams)
        ee = item[0]
        if not (np.linalg.norm(ee[:3,3]*1000-[532,y,z])<1. and ee[0,0]>.99
                and np.linalg.norm(ee[:3,2]-[0,0,-1])<.0044):
            raise ValueError('unexpected observation pose '+name)
        obs.append(item)
        pitch.append(float(d))
    return dict(**combine(obs,cams,guide_bottom),raw_pitch_mm=pitch,
                calibration=ACTIVE,sha256=files,end_monotonic_ns=run['end_monotonic_ns'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--guide-bottom-mm',type=float,help='independently measured base Z at guide underside')
    a=p.parse_args()
    report=measure(a.root,a.guide_bottom_mm)
    with (a.root/'near.json').open('x',encoding='utf8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print({k:v for k,v in report.items() if k not in ('views','sha256','calibration')})
