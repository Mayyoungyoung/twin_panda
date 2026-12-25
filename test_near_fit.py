import unittest
import numpy as np
from near_fit import NEAR, STACK, combine
from cad_aperture import rims, cameras, FILES, project
from station_calibration import active
from near_posts import POST_HEIGHT, sample
from near_hover import validate


class TestNear(unittest.TestCase):
    def setUp(self):
        self.cams=cameras(dict(np.load(active()/FILES['stereo_calib.npz'])),
                          np.loadtxt(active()/FILES['T_ee_cam.txt']))
        self.xy=[530.,20.]
        self.obs=[]
        for name,z,y in NEAR:
            ee=np.diag([1.,-1.,-1.,1.])
            ee[:3,3]=np.array([532,y,z])*.001
            corners=rims([*self.xy,-2.,-.02])
            points=[]
            for eye,cam in enumerate(self.cams):
                pixels=project(cam,(corners-ee[:3,3]*1000)@ee[:3,:3]).reshape(2,4,2)
                edge=(pixels+np.roll(pixels,-1,axis=1))*.5
                points.append(edge[:,[2 if eye else 0,1,3]])
            self.obs.append((ee,np.stack(points,axis=1)))

    def test_fusion(self):
        self.assertEqual(STACK-POST_HEIGHT,25)
        report=combine(self.obs,self.cams,-50.)
        np.testing.assert_allclose(report['centers_mm'][0],[530.,20.,-2.],atol=1e-5)
        self.assertTrue(report['xy_consistent'] and report['z_consistent'])
        self.assertFalse(report['insertion_authorized'])
        self.assertFalse(combine(self.obs,self.cams)['z_consistent'])
        self.assertFalse(combine(self.obs,self.cams,-49.)['z_consistent'])

    def test_repeat_and_lateral(self):
        with self.assertRaises(ValueError):
            combine(self.obs[:-1],self.cams)
        for i in (2,6):
            obs=list(self.obs)
            ee,points=obs[i]
            obs[i]=(ee,points+[0.,7.])
            self.assertFalse(combine(obs,self.cams)['xy_consistent'])

    def test_insufficient_edges(self):
        a=np.arange(80)*np.pi/40
        with self.assertRaises(ValueError):
            sample(np.zeros((200,200),'f'),100+20*np.c_[np.cos(a),np.sin(a)])

    def test_joint_rim(self):
        from fusion import joint_rim
        profiles=[[(.92,1),(.84,2),(.59,3)],[(.80,1),(.82,2),(1.,3)]]
        self.assertEqual(joint_rim(profiles)[0][1],1)
        with self.assertRaises(ValueError):
            joint_rim([[(.59,1)],[(1.,1)]])

    def test_grasp(self):
        e=dict(pin='pin1',lift_status='complete',median_tilt_deg=.4,axis_spread_deg=.2,
               max_static_deviation_mm=.1,median_tip_ee_mm=[.1,.3,60.],
               frames=[dict(tilt_deg=.5,p90_px=[1.,2.]) for _ in range(6)])
        validate(e)
        for k,v in [('pin','pin2'),('axis_spread_deg',1.),('lift_status','interrupted'),
                    ('max_static_deviation_mm',.25),('median_tip_ee_mm',[np.nan,0,61])]:
            with self.assertRaises(ValueError):
                validate(dict(e,**{k:v}))
        e['frames'][-1]['tilt_deg']=1.6
        with self.assertRaises(ValueError):
            validate(e)


if __name__=='__main__':
    unittest.main()
