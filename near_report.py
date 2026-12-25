"""Read-only diagnostic for a high right-pin stop. Never emits a movement target."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from near_fit import read_view, fixed_height, setup, load, digest
from hover_report import edge_samples, fit


def register(img,bg):
    # Align the static wood grain away from the shaft for each eye separately.
    out=[]
    quality=[]
    for i,(view,ref) in enumerate(zip(np.hsplit(img,2),np.hsplit(bg,2))):
        left=900 if i==0 else 0
        v=view[:235,left:left+380].mean(2)
        b=ref[:235,left:left+380].mean(2)
        mask=np.full(v.shape,255,'uint8')
        mask[:195,slice(0,175) if i else slice(245,380)]=0
        a=np.eye(2,3,dtype='f')
        score,a=cv2.findTransformECC(v,b,a,cv2.MOTION_TRANSLATION,(3,80,.0001),mask,5)
        if not (score>.95 and np.linalg.norm(a[:,2])<12):
            raise ValueError('background registration')
        quality.append(float(score))
        out.append(cv2.warpAffine(ref,a,(1280,720),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP))
    return np.hstack(out),quality


def diagnose(root):
    meta=load(root/'hover/run.json')
    if not (meta['status']=='interrupted' and meta['reason']=='RuntimeError transfer tracking/contact'):
        raise ValueError('expected interrupted high hover')
    pre=load(root/'source/silhouette_candidate.json')
    plate=load(root/'posts.json')
    cams=setup(root/'holes')
    if not (pre['pin']=='pin1' and pre['lift_status']=='complete' and len(pre['frames'])==6):
        raise ValueError('wrong lift')
    for row in pre['frames']:
        if digest(root/'source'/row['frame'])!=row['sha256']:
            raise ValueError('changed grip image')
    for filename,h in {**plate['calibration'],**plate['sha256']}.items():
        if digest(root/'holes'/filename)!=h:
            raise ValueError('changed survey')
    axis=np.median([a['shaft_to_tip_unit'] for a in pre['frames']],axis=0)
    seed=np.r_[pre['median_tip_ee_mm'],axis[:2]/axis[2]*40]
    bg=cv2.imread(str(root/'holes/z200/pair1.png')).astype('f')
    yaw=np.deg2rad(plate['yaw_deg'])
    basis=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
    target=np.asarray(plate['centers_mm'][0])
    stop=load(root/'hover/feedback.json')[-1]
    rows=[]
    last=meta['end_monotonic_ns']
    for i in range(2):
        f=root/'static'/f'burst{i}'
        a,b=load(f/'state.json')
        times=load(f/'times.json')
        if not (last<a['monotonic_ns']<=times[0]<times[1]<times[2]<=b['monotonic_ns']
                and all(r['held'] and abs(r['width']-stop['width'])<.0003
                        and np.max(abs(np.subtract(r['O_T_EE'],stop['measured'])))<.0005 for r in (a,b))):
            raise ValueError('changed state after stop')
        last=b['monotonic_ns']
        obs,pitch=read_view(f,cams)
        ee=obs[0]
        if abs(ee[2,3]-.2)>.001:
            raise ValueError('expected 200 mm inspection')
        hole,err=fixed_height([obs],cams,np.r_[target,yaw],target[2])
        predicted=ee[:3,:3]@seed[:3]+ee[:3,3]*1000
        frames=[]
        for j in range(3):
            img=cv2.imread(str(f/f'pair{j}.png')).astype('f')
            record=dict(frame=j)
            try:
                background,record['ecc']=register(img,bg)
                delta=(img-background).mean(2)
                pts=[edge_samples(ch,seed,cam) for ch,cam in zip(np.hsplit(delta,2),cams)]
                record['contour']=fit(pts,cams)
            except (ValueError,cv2.error) as ex:
                record['rejected']=str(ex)
            frames.append(record)
        rows.append(dict(held_hole_mm=hole[:3].tolist(),pitch_mm=float(pitch),edge_p95_px=err,
                         projected_tip_mm=predicted.tolist(),frames=frames))
    delta=np.median([row['projected_tip_mm'] for row in rows],axis=0)-target
    return dict(run=root.name,stop_reason=meta['reason'],dz_mm=stop['delta_mm'][2],
                fz_n=stop['wrench'][2],source_tip_ee_mm=seed[:3].tolist(),
                target_mm=target.tolist(),projected_tip_minus_hole_mm=delta.tolist(),
                projected_xy_error_mm=float(np.linalg.norm(delta[:2])),
                projected_plate_xy_mm=(basis@delta[:2]).tolist(),
                assumption='unchanged grip during transfer, not a measured current tip',
                accepted_contours=sum('contour' in f for row in rows for f in row['frames']),
                estimates=rows,insertion_authorized=False)


def draw(report):
    u,v=report['projected_plate_xy_mm']
    x,y=230+34*u,280-34*v
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="830" height="505" viewBox="0 0 830 505">
<rect width="830" height="505" fill="#f6f8fb"/>
<g font-family="Microsoft YaHei, sans-serif" fill="#173048">
<text x="35" y="45" font-size="24" font-weight="bold">右销与方孔 · 孔口平面投影</text>
<text x="36" y="75" font-size="15">假设转运后夹持姿态不变。图中为推算位置，未通过持销复核。</text>
<rect x="94" y="144" width="272" height="272" fill="white" stroke="#126f73" stroke-width="3"/>
<path d="M 60 280 H 415 M 230 105 V 445" stroke="#88a1ac" stroke-dasharray="5 4"/>
<circle cx="230" cy="280" r="17" fill="#a4e3d0" stroke="#126f73"/>
<circle cx="{x}" cy="{y}" r="112.2" fill="none" stroke="#a25824" stroke-dasharray="6 4" stroke-width="2"/>
<circle cx="{x}" cy="{y}" r="91.8" fill="#f99751" fill-opacity=".32" stroke="#c35625" stroke-width="3"/>
<path d="M230 280 L{x} {y}" stroke="#80351a" stroke-width="2"/>
<circle cx="{x}" cy="{y}" r="5" fill="#c35625"/><circle cx="230" cy="280" r="4" fill="#126f73"/>
<text x="436" y="144" font-size="18">预计销尖与孔心的平面距离</text>
<text x="435" y="200" fill="#b44920" font-size="45" font-weight="bold">{report['projected_xy_error_mm']:.2f} mm</text>
<g font-size="17"><text x="436" y="247">绿色方框　8 × 8 mm 方孔</text>
<text x="436" y="280">绿色圆心　0.5 mm 目标范围</text>
<text x="436" y="313">橙色实线　销尖直径 5.4 mm</text>
<text x="436" y="346">橙色虚线　销杆直径 6.6 mm</text>
<text x="436" y="400">右方沿两孔连线指向另一孔</text>
<text x="436" y="430">上方为该方向逆时针旋转 90°</text></g>
<text x="36" y="481" font-size="14">按 CAD 名义尺寸等比例绘制。轴线倾斜带来的截面变化未计入。仅供诊断。</text>
</g></svg>"""


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    result=diagnose(root)
    (root/'inspection.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (root/'projection.svg').write_text(draw(result),encoding='utf8')
    print({k:v for k,v in result.items() if k!='estimates'})
