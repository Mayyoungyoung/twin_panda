"""Synthetic, no camera or FCI. Uses the station intrinsics on 901."""
import unittest
import cv2
import numpy as np
from handeye_fit import grid,corners,solve,project,tf,transform
from handeye_capture import CALIB,CENTER,SETTINGS,target
from pin_tip_fit import reconstruct


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.c=dict(np.load(CALIB/'output/stereo_calib.npz'))
        self.X=np.loadtxt(CALIB/'handeye_result/T_ee_cam.txt')

    def test_order(self):
        im=np.full((440,600),255,np.uint8)
        for y in range(7):
            for x in range(10):
                if (x+y)%2==0:
                    im[80+40*y:120+40*y,100+40*x:140+40*x]=0
        np.testing.assert_allclose(corners(im)[0],[139.5,119.5],atol=.6)
        np.testing.assert_allclose(corners(cv2.rotate(im,cv2.ROTATE_180))[0],[459.5,319.5],atol=.6)
        with self.assertRaises(ValueError):
            grid(90,100)

    def test_joint_fit(self):
        B=tf(np.array([[0,1,0],[1,0,0],[0,0,-1]]),CENTER)
        obj=grid(96.5,96.)
        poses=[target(*s) for s in SETTINGS]
        rows=[(e,project(self.c,np.linalg.inv(e@self.X)@B,obj)) for e in poses]
        prior=self.X@transform([.01,0.,.01,.006,-.002,0])
        with self.assertRaises(ValueError):
            solve(self.c,prior,obj,[rows[0]]*16)
        rows[-1][1][:,:,0]+=.4
        answer=solve(self.c,prior,obj,rows)
        np.testing.assert_allclose(answer['ee_T_left_m'],self.X,atol=1e-6)
        self.assertGreater(answer['holdout_rms_px'],.15)

    def test_print_scale(self):
        obj=grid(96.5,96.).reshape(6,9,3)*1000
        np.testing.assert_allclose(obj[-1,-1]-obj[0,0],[138.96,86.4,0])
        np.testing.assert_allclose(np.ptp(grid(96.5,96.,outer=True),axis=0)*1000,
                                   [173.7,120.96,0])
        np.testing.assert_allclose(np.ptp(grid(100,100,outer=True),axis=0)*1000,
                                   [180,126,0])
        for bad in [94.,103.,np.nan]:
            with self.assertRaises(ValueError):
                grid(100.,bad)

    def test_pin(self):
        p=np.array([[.001,-.001,.070],[0.,0.,.056]])
        uv=project(self.c,np.linalg.inv(self.X),p)
        out=reconstruct(self.c,self.X,*uv)
        np.testing.assert_allclose(out['tip_ee_mm'],1000*p[0],atol=.05)
        uv[1,0,1]+=12
        with self.assertRaises(ValueError):
            reconstruct(self.c,self.X,*uv)
