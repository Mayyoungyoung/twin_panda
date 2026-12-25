"""Offline checks for the STYT camera profile and depth conversion."""
from pathlib import Path
from types import SimpleNamespace
import shutil
import tempfile
import unittest

import numpy as np
import cv2

from station_calibration import active, FILES, configure_live_ffs, snapshot


class TestCalibration(unittest.TestCase):
    def test_bundle(self):
        cam = SimpleNamespace()
        configure_live_ffs(cam)
        c = dict(np.load(active()/FILES['stereo_calib.npz']))
        hand = np.loadtxt(active()/FILES['T_ee_cam.txt'])
        np.testing.assert_allclose(hand[:3,:3].T@hand[:3,:3], np.eye(3), atol=1e-9)
        self.assertAlmostEqual(np.linalg.det(hand[:3,:3]), 1.)
        np.testing.assert_allclose(hand[-1],[0,0,0,1])
        self.assertEqual((cam.CALIB_W, cam.CALIB_H), (1280,720))
        self.assertAlmostEqual(cam.BASELINE, .12167823228)
        self.assertAlmostEqual(cam.FX_RECT_ORI, 1125.5991172)
        for name in ('R','T','K1','K2','R1','R2','P1','P2','D1','D2'):
            np.testing.assert_array_equal(getattr(cam,name), c[name])
        np.testing.assert_allclose(cam.R2@cam.R, cam.R1, atol=1.e-8)
        np.testing.assert_allclose(cam.R2@cam.T, [[-cam.BASELINE],[0],[0]], atol=1.e-8)

    def test_depth_to_hand(self):
        rig = SimpleNamespace()
        configure_live_ffs(rig)
        hand = np.loadtxt(active()/FILES['T_ee_cam.txt'])
        left = np.array([.051,-.025,.292])
        right = rig.R@left+rig.T.ravel()
        def rectify(x,k,d,r,p):
            uv=cv2.projectPoints(x[None], np.zeros(3), np.zeros(3), k, d)[0]
            return cv2.undistortPoints(uv,k,d,R=r,P=p).ravel()
        l=rectify(left,rig.K1,rig.D1,rig.R1,rig.P1)
        r=rectify(right,rig.K2,rig.D2,rig.R2,rig.P2)
        self.assertAlmostEqual(l[1],r[1],places=5)
        z=rig.FX_RECT_ORI*rig.BASELINE/(l[0]-r[0])
        xyz=np.linalg.solve(rig.P1[:,:3],np.r_[l,1])*z
        np.testing.assert_allclose(hand@np.r_[rig.R1.T@xyz,1],hand@np.r_[left,1],atol=1.e-8)

    def test_pair_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for k,f in FILES.items():
                shutil.copyfile(active()/f,root/k)
            self.assertEqual(snapshot(root),'styt_20261225')
            np.savetxt(root/'T_ee_cam.txt',np.eye(4))
            with self.assertRaises(ValueError):
                snapshot(root)


if __name__=='__main__':
    unittest.main()
