"""Export the surveyed initial state and a portable MuJoCo scene."""
import argparse
from planner import prep, make_scene, Path, digest
from experiments.real.sliding_table_20261123.export_sim import portable_scene
import mujoco
import numpy as np
from PIL import Image


def preview(root):
    out=root/'digital_twin'
    out.mkdir(exist_ok=False)
    layout=prep.read(root/'layout.json')
    if digest(prep.read(root/'scene.json'))!=layout['scene_digest']:
        raise ValueError('wrong scene')
    _,s,_,_=make_scene(layout,out/'geometry')
    q=s.ctx.data.qpos.copy()
    portable_scene(out/'geometry/stage_v12_scene.xml',out,{'qpos':[q]})
    m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'))
    d=mujoco.MjData(m)
    d.qpos[:]=q
    mujoco.mj_forward(m,d)
    m.vis.global_.offwidth=1280
    m.vis.global_.offheight=800
    r=mujoco.Renderer(m,height=800,width=1280)
    for label,center,dist,elev,azi in [('overview',[-.31,.045,1.015],1.32,-29,-140),
                                      ('parts',[-.14,.07,.796],.82,-72,-93)]:
        cam=mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:]=center
        cam.distance=dist
        cam.elevation=elev
        cam.azimuth=azi
        r.update_scene(d,camera=cam)
        Image.fromarray(r.render()).save(out/(label+'.png'))
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    preview(p.parse_args().root.resolve())
