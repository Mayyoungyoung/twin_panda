"""Read-only stereo and idle-state audit. Never commands motion."""
import argparse
from pathlib import Path
import numpy as np
from vision import station, vision, save_json
import sliding_table_disparity as disparity


def compare(current,anchor):
    p,q,m=disparity.features(current)
    a,b,n=disparity.features(anchor)
    posts=p-a
    pins=q-b
    mask=m&n
    center=float(np.median(posts[:,:,0][mask]))
    data=dict(posts=posts,pins=pins,stable=mask,median_post_dx_px=center,
              max_pin_residual_px=np.max(abs(pins[:,:,0]-center)))
    try:
        data['accepted_shift_px']=disparity.estimate(posts,pins,mask)
    except ValueError as exc:
        data['rejected']=str(exc)
    return data


def idle():
    from panda_py import libfranka as f
    robot=f.Robot(station.HOST)
    samples=[robot.read_once() for _ in range(250)]
    values=np.array([row.O_F_ext_hat_K for row in samples])
    hand=f.Gripper(station.HOST).read_once()
    def stats(a):
        return np.percentile(np.linalg.norm(a,axis=1),[0,50,100])
    return dict(mode=str(samples[-1].robot_mode),grasped=hand.is_grasped,width=hand.width,
                q=samples[-1].q,force_N_min_median_max=stats(values[:,:3]),
                torque_Nm_min_median_max=stats(values[:,3:]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--idle',action='store_true',help='read live FCI, no commands')
    a=p.parse_args()
    station.cv2.setNumThreads(1)
    audit={}
    if a.idle:
        audit['idle']=idle()
        print(audit['idle'])
    for name in ['camera','robot/stop','resume_stop/stop']:
        folder=a.root/name
        if not (folder/'rail2/pair2.png').exists():
            continue
        try:
            row=compare(folder,vision.ARCHIVE['stop'])
            print(name,row['max_pin_residual_px'],row.get('rejected','ok'))
            audit[name]=row
        except ValueError as exc:
            audit[name]=dict(rejected=str(exc))
    from datetime import datetime
    save_json(a.root/datetime.now().strftime('audit_%Y%m%d_%H%M%S.json'),audit)
