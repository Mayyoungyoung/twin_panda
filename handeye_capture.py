"""901 only. No operation moves the arm except the explicit supervised capture mode."""
import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from handeye_fit import tf, grid, observe, project, local_board
from vision import CALIB, station, JointPlan, kinematics, straight_line, ready, capture

# Nominal center of board. Long printed edge parallel to base Y.
CENTER=np.array([.350,0.,0.])
SETTINGS=[
    (10,0,0,445),(8,7,15,445),(0,10,25,450),(-8,7,30,460),
    (-10,0,25,445),(-7,-7,10,460),(0,-10,0,450),(8,-7,-12,455),
    (5,0,-28,435),(0,7,-32,465),(-7,0,-25,455),(0,-6,-15,440),
    (6,-4,21,450),(-6,4,12,445),(-5,-6,-20,465),(6,6,-15,435)]


OFFSET_SETTINGS=[
    (0,0,0,410,-.034,-.05),(0,0,0,470,.045,-.05),
    (0,0,0,470,.045,.08),(0,0,0,410,-.035,.07),
    (0,0,25,455,-.015,.00),(0,0,30,460,.03,-.055),
    (8,0,25,440,-.035,.045),(8,0,0,454,.045,.09),
    (-9,0,0,454,.05,-.09),(-8,0,-22,438,-.038,-.055),
    (0,0,-25,446,.025,.045),(0,0,-30,468,.014,-.015),
    (-4,-8,-8,450,.038,.042),(0,7,10,455,-.044,-.06),
    (0,0,14,428,.025,-.02),(0,0,-14,466,-.038,-.01)]


def target(rx,ry,rz,z,dx=0.,dy=0.):
    R=Rotation.from_euler('xyz',[rx,ry,rz],degrees=True).as_matrix()
    return tf(R@np.diag([1.,-1.,-1.]),CENTER+R@np.array([.025,0,z*.001])+[dx,dy,0])


def path(settings=SETTINGS):
    plan=JointPlan(station.HOME)
    q0=np.array(station.HOME)
    for setting in settings:
        q=straight_line(q0.copy(),target(*setting))[0][-1]
        plan.joint(q,.044)
    plan.joint(q0,.044)
    for step in plan.steps:
        start,end=step.points
        if (np.max(abs(end-start))>.95 or not np.all(
                abs(end-[0,0,0,-1.57,0,1.85,0])<[2.6,1.5,2.6,1.25,2.6,1.55,2.6])):
            raise ValueError('joint corridor')
        v=(end-start)/step.seconds(start)
        factor=1.
        for q in np.linspace(start,end,151):
            T,J=kinematics(q)
            if not (np.all(T[:3,3]>[.26,-.20,.38]) and np.all(T[:3,3]<[.53,.20,.50])
                    and T[2,2]<-.95):
                raise ValueError('outside high corridor '+str(T[:3,3]))
            factor=max(factor,np.linalg.norm(J[:3]@v)/.08,
                       np.linalg.norm(J[3:]@v)/.25,np.max(abs(v))*1.875/.4/1.7)
        step.speed/=factor
    print('Offline driver preview (segments, seconds)',station.verify(plan,station.load_driver()))
    return plan


def check_board(B):
    # A half turn about the printed normal preserves the centered footprint.
    # Retain the detected corner order for the fit. Never rotate the trajectory.
    if not (np.isfinite(B).all() and np.linalg.norm(B[:3,3]-CENTER)<=.045
            and B[2,2]<=-.98 and abs(B[0,1])>=.95):
        raise ValueError('board position or orientation')
    print('Printed board orientation (deg)',180 if B[0,1]<0 else 0)


def coverage(plan,board,c,X,outer):
    for i,step in enumerate(plan.steps):
        uv=project(c,np.linalg.inv(step.target@X)@board,outer)
        margin=np.min(np.minimum(uv,[1280,720]-uv))
        if not margin>25:
            raise ValueError(f'view {i} cropped; predicted margin {margin:.1f} px')
    print('Predicted board coverage OK. Check physical clearance separately.')


def shot(run,name):
    time.sleep(.7)
    try:
        capture(run,name)
    except RuntimeError as exc:
        folder=run.root/name
        if (str(exc)!='腕部相机无画面' or not folder.is_dir() or any(folder.iterdir())
                or (run.root/'STOP').exists() or (run.root.parent/'STOP').exists()):
            raise
        print('Empty camera buffer, one stationary retry at',name,flush=True)
        folder.rename(run.root/(name+'_empty'))
        time.sleep(1.)
        capture(run,name)
    return observe(run.root/name)


def run_calibration(root,mode,scale,offset=False):
    settings=OFFSET_SETTINGS if offset else SETTINGS
    outer=grid(*scale,outer=True)
    obj=grid(*scale)
    X=np.loadtxt(CALIB/'handeye_result/T_ee_cam.txt')
    c=dict(np.load(CALIB/'output/stereo_calib.npz'))
    if mode=='preview':
        board=tf(np.array([[0,1,0],[1,0,0],[0,0,-1]]),CENTER)
        coverage(path(settings),board,c,X,outer)
        return
    if not root or root.exists() or (root.parent/'STOP').exists():
        raise ValueError('use a new output path and check stop state')
    plan=path(settings) if mode=='capture' else None
    if plan and input('Supervised clear cell, empty HOME, fixed board, E-stop ready. Type CAPTURE: ')!='CAPTURE':
        raise RuntimeError('cancelled')
    ready()
    with station.session(station.HOST,'handeye' if plan else 'board_check',root,video=False) as run:
        station.check_home(run)
        for fn in ('output/stereo_calib.npz','handeye_result/T_ee_cam.txt'):
            shutil.copy2(CALIB/fn,root)
        (root/'gauges.json').write_text(json.dumps(scale))
        (root/'settings.json').write_text(json.dumps(settings))
        e,uv=shot(run,'start')
        B=e@X@local_board(c,obj,uv)
        print('Estimated board center in base mm',1000*B[:3,3])
        check_board(B)
        if plan is None:
            coverage(path(settings),B,c,X,outer)
            return
        coverage(plan,B,c,X,outer)
        ready_guard=lambda: ((root/'STOP').exists() or (root.parent/'STOP').exists()
                             or run.rec.hand.read_once().is_grasped)
        for i,step in enumerate(plan.steps):
            if ready_guard():
                raise RuntimeError('capture stopped')
            station.play(run,step,'handeye')
            q,ee=run.current()
            if (not np.allclose(q,step.points[-1],atol=.005,rtol=0)
                    or not np.allclose(ee[:3,3],step.target[:3,3],atol=.002,rtol=0)
                    or ready_guard()):
                raise RuntimeError('capture tracking or state error')
            if i==len(settings):
                station.check_home(run)
            _,uv=shot(run,'end' if i==len(settings) else f'v{i:02d}')
            local_board(c,obj,uv)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['preview','check','capture'],nargs='?',default='preview')
    parser.add_argument('root',type=Path,nargs='?')
    parser.add_argument('--offset',action='store_true',help='independent high translations and rotations')
    parser.add_argument('--gauges',type=float,nargs=2,metavar=('HORIZONTAL_MM','VERTICAL_MM'))
    opt=parser.parse_args()
    if opt.mode!='preview' and not opt.gauges:
        parser.error('measure the two 100 mm gauges first')
    cv2.setNumThreads(1)
    run_calibration(opt.root,opt.mode,opt.gauges or [100.,100.],opt.offset)
