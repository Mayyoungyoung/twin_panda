"""Offline clearance audit for an interrupted stop insertion. No robot imports."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def geometry(twin):
    posts=[]
    for g in ET.parse(twin/'scene.xml').iter('geom'):
        if g.get('name','').startswith('stop_locator_'):
            x,y,_=np.fromstring(g.get('pos'),sep=' ')*1000
            radius=np.fromstring(g.get('size'),sep=' ')[0]*1000
            # Long axis points away from the board. Short axis follows the rail.
            posts.append([-y,x,radius])
    a=np.array(posts)
    if a.shape!=(4,3) or not np.isfinite(a).all() or np.min(a[:,2])<=0:
        raise ValueError('need four cylindrical posts')
    a[:,:2]-=a[:,:2].mean(0)
    a=a[np.lexsort((a[:,1],a[:,0]))]
    mesh,=(twin/'assets').glob('*03_end_stop.stl')
    dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('attr','<u2')])
    xyz=np.fromfile(mesh,dtype=dtype,offset=84)['v'].reshape(-1,3)
    footprint=xyz[xyz[:,2]==xyz[:,2].min(),:2]
    half=np.ptp(footprint,axis=0)[::-1]/2
    for corner in np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*half[::-1]:
        if np.linalg.norm(footprint-corner,axis=1).min()>.01:
            raise ValueError('nonrectangular stop footprint')
    return a,half


def clearance(posts,half,xy,yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    local=(posts[:,:2]-xy)@np.array([[c,-s],[s,c]])
    return np.linalg.norm(np.maximum(abs(local)-half,0),axis=1)-posts[:,2]


def review(root,board_mm,side):
    if not np.isfinite(board_mm) or board_mm<0:
        raise ValueError('invalid distance')
    path=root/'resume_stop'
    posts,half=geometry(root/'digital_twin')
    landing=read(path/'stop_landing.json')
    feedback=read(path/'feedback.json')
    stage=read(path/'run.json')
    if (stage['status']!='interrupted' or feedback[-1]['label']!='stop unload'
            or not feedback[-1]['held'] or not landing['checks'][-1]['contact']):
        raise ValueError('expected held stop after contact and relief')
    seat=np.array(landing['seat'])
    seat[:2,3]+=np.array(landing['hover_seat_shift_mm'])*.001
    x=seat[:2,0]/np.linalg.norm(seat[:2,0])
    if x[0]<.95:
        raise ValueError('unexpected fixture orientation')
    axes=np.array([x,[-x[1],x[0]]])
    grasp=np.array(read(path/'stop_hold.json')['pose'])
    pick=np.array(landing['pick'])
    def project(ee):
        rot=ee[:3,:3]@grasp[:3,:3].T
        delta=rot@pick[:3,:3]@seat[:3,:3].T
        center=ee[:3,3]+rot@(np.r_[pick[:2,3],0.]-grasp[:3,3])
        xy=axes@((center[:2]-seat[:2,3])*1000-landing['ee_calibration_mm'])
        yaw=np.arctan2(delta[1,0],delta[0,0])
        reserve=11.*np.linalg.norm(delta[:2,2])+np.linalg.norm(half)*(1.-delta[2,2])+.12
        rows=[]
        for d in (0.,board_mm):
            gaps=clearance(posts,half,xy-[d,0],yaw)
            rows.append(dict(toward_board_mm=d,geometric_mm=gaps.tolist(),
                             with_station_reserve_mm=(gaps-reserve).tolist()))
        return dict(center_local_mm=xy.tolist(),yaw_deg=float(np.degrees(yaw)),cases=rows)
    states=read(path/'static_inspection/unloaded/state.json')
    poses=np.array([r['O_T_EE'] for r in states])
    if (poses.shape!=(2,4,4) or not np.allclose(poses[0],poses[1],rtol=0,atol=.0002)
        or not np.allclose(poses[0],feedback[-1]['measured'],rtol=0,atol=.00025)):
        raise ValueError('pose changed after relief')
    check=landing['checks'][-1]
    z_rise=1000*(feedback[-1]['measured'][2][3]-feedback[-2]['measured'][2][3])
    return dict(measured_ee_rise_mm=z_rise,
                model_bottom_above_post_at_trigger_mm=check['gap_mm']-11.,
                model_lowest_corner_above_post_at_trigger_mm=min(check['corner_gap_mm'])-11.,
                mode='offline_only',reported_contact_side=side,
                assumption='Rigid grasp and nominal geometry. Planar clearance during descent only. Cannot verify actual contact or authorize motion.',
                order=['board_minus','board_plus','outer_minus','outer_plus'],
                posts_local_x_y_radius_mm=posts.tolist(),stop_half_extents_mm=half.tolist(),
                contact=project(np.array(feedback[-2]['measured'])),
                after_relief=project(poses[0]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--board-mm',type=float,required=True)
    p.add_argument('--observed-side',choices=['board','outer','unknown'],default='unknown')
    a=p.parse_args()
    print(json.dumps(review(a.root,a.board_mm,a.observed_side),indent=2,allow_nan=False))
