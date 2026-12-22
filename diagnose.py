"""Read-only stereo and idle-state audit. Never commands motion."""
import argparse
from pathlib import Path
import numpy as np
from vision import station, vision, save_json
from repeatability import shared_shift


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
    for name in ['robot/stop','resume_stop/stop']:
        folder=a.root/name
        if not (folder/'rail2/pair2.png').exists():
            continue
        try:
            row=shared_shift(a.root/'camera',folder)
            print(name,row['max_pin_residual_px'],row.get('rejected','ok'))
            audit[name]=row
        except ValueError as exc:
            audit[name]=dict(rejected=str(exc))
    from datetime import datetime
    save_json(a.root/datetime.now().strftime('audit_%Y%m%d_%H%M%S.json'),audit)
