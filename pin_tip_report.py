"""Compare one held-pin burst pair under three independent calibration choices.
Input marks are reviewed corresponding physical points on the original raw images.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pin_tip_fit import reconstruct


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def images(root):
    return [root/'held'/f'burst{i}'/f'pair{j}.png' for i in range(2) for j in range(3)]


def manifest(root):
    if load(root/'held/run.json')['status']!='complete':
        raise ValueError('incomplete held capture')
    result=[]
    for file in images(root):
        result.append(dict(frame=file.relative_to(root).as_posix(),
                           sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                           left=None,right=None))
    return result


def summarize(c,X,rows):
    if len(rows)!=6:
        raise ValueError('need two bursts of three')
    points=[reconstruct(c,X,o['left'],o['right']) for o in rows]
    tips=np.array([p['tip_ee_mm'] for p in points])
    axes=np.array([p['shaft_to_tip_unit'] for p in points])
    axis=np.median(axes,axis=0)
    axis/=np.linalg.norm(axis)
    center=np.median(tips,axis=0)
    spread=np.max(np.linalg.norm(tips-center,axis=1))
    variation=np.max(np.degrees(np.arccos(np.clip(axes@axis,-1.,1.))))
    return dict(median_tip_ee_mm=center.tolist(),shaft_to_tip_unit=axis.tolist(),
                max_tip_deviation_mm=float(spread),max_axis_change_deg=float(variation),
                burst_shift_mm=float(np.linalg.norm(np.median(tips[:3],0)-np.median(tips[3:],0))),
                frames=points)


def report(root,cal,rows):
    for rec,ref in zip(rows,manifest(root)):
        if rec['frame']!=ref['frame'] or rec['sha256']!=ref['sha256']:
            raise ValueError('mismatched frames')
    for fn in ['stereo_calib.npz','T_ee_cam.txt']:
        if (root/'camera'/fn).read_bytes()!=(cal/fn).read_bytes():
            raise ValueError('calibration differs from comparison baseline')
    original=dict(np.load(cal/'stereo_calib.npz'))
    candidates={'current':(original,np.loadtxt(cal/'T_ee_cam.txt')),
                'joint':(original,np.array(load(cal/'joint_candidate.json')['ee_T_left_m'])),
                'stereo_joint':(dict(np.load(cal/'stereo_candidate.npz')),
                   np.array(load(cal/'stereo_audit.json')['models']['joint']['ee_T_left_m']))}
    results={}
    for name,(c,X) in candidates.items():
        try:
            results[name]=summarize(c,X,rows)
        except ValueError as exc:
            results[name]=dict(rejected=str(exc))
    return dict(candidate_only=True,pin=load(root/'held/preflight.json')['pin'],
                repeated_grasps=1,models=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--calibration',type=Path)
    p.add_argument('--marks',type=Path)
    a=p.parse_args()
    if not a.marks:
        print(json.dumps(manifest(a.root),indent=2))
    else:
        if not a.calibration:
            p.error('need the paired calibration directory')
        result=report(a.root,a.calibration,load(a.marks))
        (a.root/'tip_report.json').write_text(json.dumps(result,allow_nan=False,indent=2))
        print(json.dumps(result,indent=2))
        if all('rejected' in m for m in result['models'].values()):
            raise SystemExit('no usable calibration for these marks')
