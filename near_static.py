"""Read-only inspection after a high tracking stop. No arm or gripper commands."""
import argparse
import time
from pathlib import Path
import cv2
import numpy as np
from pin_calibration import check_stop, s, stationary_capture, check_burst, load, save_json


def side(folder):
    import pyrealsense2 as rs
    ds=[d for d in rs.context().devices if 'D435' in d.get_info(rs.camera_info.name)]
    if len(ds)!=1:
        raise ValueError('need one D435')
    config=rs.config()
    config.enable_device(ds[0].get_info(rs.camera_info.serial_number))
    config.enable_stream(rs.stream.color,1280,720,rs.format.bgr8,6)
    config.enable_stream(rs.stream.depth,1280,720,rs.format.z16,6)
    pipe=rs.pipeline()
    profile=pipe.start(config)
    try:
        align=rs.align(rs.stream.color)
        for _ in range(14):
            frames=pipe.wait_for_frames()
        for i in range(3):
            frames=align.process(pipe.wait_for_frames())
            color=frames.get_color_frame()
            depth=frames.get_depth_frame()
            if not color or not depth:
                raise ValueError('missing RealSense frame')
            if not cv2.imwrite(str(folder/f'side{i}.png'),np.asanyarray(color.get_data())):
                raise IOError('RGB write')
            np.save(folder/f'depth{i}.npy',np.asanyarray(depth.get_data()))
        k=color.profile.as_video_stream_profile().intrinsics
        save_json(folder/'side.json',dict(fx=k.fx,fy=k.fy,cx=k.ppx,cy=k.ppy,model=str(k.model),
                  coeffs=k.coeffs,depth_m=profile.get_device().first_depth_sensor().get_depth_scale(),
                  extrinsics_to_robot=None))
    finally:
        pipe.stop()


class Reader:
    def __init__(self,root):
        from panda_py import libfranka
        self.root=root/'static'
        self.rec=self
        self.arm=libfranka.Robot(s.HOST)
        self.hand=libfranka.Gripper(s.HOST)
        self.ref=load(root/'hover/feedback.json')[-1]

    def read_state(self):
        r=self.arm.read_once()
        g=self.hand.read_once()
        ee=np.array(r.O_T_EE).reshape(4,4,order='F')
        if not (str(r.robot_mode).endswith('kIdle') and np.max(np.abs(r.dq))<.04
                and g.is_grasped and abs(g.width-self.ref['width'])<.0003
                and np.max(abs(ee-self.ref['measured']))<.0005):
            raise RuntimeError('not stationary with same grip')
        return dict(monotonic_ns=time.monotonic_ns(),O_T_EE=ee,dq=r.dq,width=g.width,held=g.is_grasped)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root.resolve()
    check_stop(root)
    meta=load(root/'hover/run.json')
    if meta.get('reason')!='RuntimeError transfer tracking/contact' or meta['status']!='interrupted':
        raise ValueError('require interrupted inspection')
    r=Reader(root)
    r.read_state()
    r.root.mkdir()
    for i in range(2):
        name=f'burst{i}'
        stationary_capture(r,name,True)
        check_burst(r.root/name)
    r.read_state()
    side(r.root)
    save_json(r.root/'after.json',r.read_state())
