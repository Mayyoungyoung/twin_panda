"""Offline-only audit of the seated square and the carried pin. No motion outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from pin_silhouette import fit, hull, surface, load
from relative_check import burst, reference, relative, setup


def edge_samples(signal,model,cam):
    polygon=hull(surface(model),cam)
    mask=np.zeros((225,1280),dtype='uint8')
    cv2.fillConvexPoly(mask,np.rint(polygon).astype('int32'),255)
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[-2]
    if not contours:
        raise ValueError('model outside image')
    pts=max(contours,key=cv2.contourArea).reshape(-1,2).astype(float)
    mid=pts.mean(0)
    tan=np.roll(pts,-6,axis=0)-np.roll(pts,6,axis=0)
    n=tan[:,::-1]*[1,-1]
    n/=np.maximum(1.e-6,np.linalg.norm(n,axis=1,keepdims=True))
    n*=np.sign(((pts-mid)*n).sum(1))[:,None]
    keep=np.all((pts>[16,16])&(pts<[1263,208]),axis=1)
    pts,n=pts[keep],n[keep]
    if len(pts)<65:
        raise ValueError('insufficient predicted contour')
    samples=pts[:,None,:]+np.arange(-14,15)[None,:,None]*n[:,None,:]
    g=cv2.GaussianBlur(signal.astype('f'),(9,9),2.)
    val=cv2.remap(g,samples.astype('f'),None,cv2.INTER_LINEAR)
    grad=val[:,:-4]-val[:,4:]
    peak=grad.argmax(1)
    ix=np.flatnonzero((peak>1)&(peak<23)&(grad.max(1)>2.)&
                      (val[:,:8].mean(1)-val[:,-5:].mean(1)>4.))
    k=peak[ix]
    a,b,c=grad[ix,k-1],grad[ix,k],grad[ix,k+1]
    sub=.5*(c-a)/np.maximum(2*b-a-c,1.e-5)
    result=pts[ix]+n[ix]*(k-12+sub)[:,None]
    if len(ix)<65 or max(np.ptp(result,axis=0))<45:
        raise ValueError('insufficient gradient support')
    return result[::2]


def consistency_gate(out):
    # Never estimate a correction from only the subset of sharp frames.
    if len(out)!=4 or any('estimate' not in r for r in out):
        return 'incomplete two-height evidence'
    offsets=np.array([r['estimate']['hole_minus_tip_xy_mm'] for r in out])
    axes=np.array([frame['shaft_to_tip_unit'] for row in out for frame in row['tips']])
    if not np.isfinite(axes).all() or not np.isfinite(offsets).all():
        return 'nonfinite result'
    if np.min(axes@axes.T)<np.cos(np.deg2rad(1.)):
        return 'inconsistent shaft orientation'
    if np.max(np.linalg.norm(offsets[:,None]-offsets,axis=2))>.25:
        return 'inconsistent readings'
    # This is only an observation screen, not a confidence interval.
    if any(np.linalg.norm(e['hole_minus_tip_xy_mm'])+e['scatter_mm']+
           e['slope_sensitivity_mm']>=.5 for e in [r['estimate'] for r in out]):
        return 'outside 0.5 mm observation budget'
    return 'requires independent verification'


def compare(root,folder,level,cams,seed,model):
    empty=root/'holes'/level
    row=burst(folder,cams)
    static=np.array(load(empty/'state.json')[0]['O_T_EE'])
    pose=np.array(row['ee'])
    a,b=load(folder/'state.json')
    times=load(folder/'times.json')
    if not (len(times)==3 and a['monotonic_ns']<=times[0]<times[1]<times[2]<=b['monotonic_ns']):
        raise ValueError('timestamps outside stationary observation')
    if (np.linalg.norm(pose[:3,3]-static[:3,3])>.0003 or
        np.linalg.norm(pose[:3,:3]-static[:3,:3])>.002):
        raise ValueError('empty background pose changed')
    background=cv2.imread(str(empty/'pair1.png'))
    if background is None or background.shape!=(720,2560,3):
        raise ValueError('missing same-height background')
    # Same-run empty view suppresses the low contrast table and fixture.
    frames=[]
    errors=[]
    for i in range(3):
        img=cv2.imread(str(folder/f'pair{i}.png'))
        delta=(img.astype('f')-background).mean(2)
        try:
            points=[edge_samples(ch,seed,cam) for ch,cam in zip(np.hsplit(delta,2),cams)]
            frames.append(dict(frame=i,**fit(points,cams)))
        except ValueError as ex:
            errors.append(dict(frame=i,error=str(ex)))
    result=dict(holes=row,level=level,path=folder.relative_to(root).as_posix(),tips=frames,errors=errors)
    if not errors:
        try:
            result['estimate']=relative(row,frames,model)
        except ValueError as ex:
            errors.append(dict(error=str(ex)))
    return result


def analyze(root):
    ref=reference(root)
    cams=setup(root/'holes')
    lift=load(root/'source/silhouette_candidate.json')
    if lift.get('pin')!='pin1' or lift.get('lift_status')!='complete':
        raise ValueError('unverified right lift')
    for file in ['T_ee_cam.txt','stereo_calib.npz']:
        if (root/'holes'/file).read_bytes()!=(root/'source/camera'/file).read_bytes():
            raise ValueError('different camera parameters')
    for frame in lift['frames']:
        file=root/'source'/frame['frame']
        if hashlib.sha256(file.read_bytes()).hexdigest()!=frame['sha256']:
            raise ValueError('different pickup frame')
    t=lift['frames'][1]
    axis=np.array(t['shaft_to_tip_unit'])
    seed=np.r_[t['tip_ee_mm'],axis[:2]/axis[2]*40]
    approach=load(root/'approach/run.json')
    if approach['status']=='complete':
        groups=[('approach/z150','z150',approach),('approach/z120','z120',approach)]
    else:
        diag=load(root/'diagnostic/observation.json')
        second=load(root/'second_hover/run.json')
        if not (approach['status']=='interrupted' and diag['kind']=='idle_only'
                and diag['cause']==approach['reason'] and second['status']=='complete'
                and approach['end_monotonic_ns']<diag['start_monotonic_ns']
                <diag['end_monotonic_ns']<second['start_monotonic_ns']):
            raise ValueError('unmatched interruption evidence')
        groups=[('diagnostic','z150',diag),('second_hover','z120',second)]
    last=load(root/'source/held/run.json')['end_monotonic_ns']
    rows=[]
    for group,level,session in groups:
        for i in range(2):
            folder=root/group/f'burst{i}'
            try:
                times=load(folder/'times.json')
                if not max(last,session['start_monotonic_ns'])<times[0]<times[-1]<session['end_monotonic_ns']:
                    raise ValueError('inconsistent frame sequence')
                last=times[-1]
                rows.append(compare(root,folder,level,cams,seed,ref['model']))
            except (ValueError,FileNotFoundError) as ex:
                rows.append(dict(level=level,path=str(folder.relative_to(root)),errors=[str(ex)]))
    return dict(observations_only=True,approach=approach,
                model=ref['model'],observations=rows,decision=consistency_gate(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    f=p.parse_args().root
    data=analyze(f)
    (f/'hover_report.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    for row in data['observations']:
        print(row['path'],row.get('estimate',row['errors']))
    print(data['decision'])
