import unittest
import numpy as np
from pin_calibration import (survey_path, pickup, preflight, PINS, s, NOMINAL,
                             specs, check_area, route, CALIB, fuse_features)
from handeye_fit import project
from pin_tip_report import summarize


class PinTests(unittest.TestCase):
    def test_silhouette_candidate(self):
        import cv2
        from pin_silhouette import surface, cameras, hull, outline_points, fit
        cams=cameras(dict(np.load(CALIB/'output/stereo_calib.npz')),
                     np.loadtxt(CALIB/'handeye_result/T_ee_cam.txt'))
        blank=np.full((720,1280,3),105,dtype=np.uint8)
        with self.assertRaises(ValueError):
            outline_points(blank,0)
        for v in (np.array([0.,0.,65.,0.,0.]),np.array([1.,-2.,64.,1.5,-1.])):
            edges=[]
            for i,cam in enumerate(cams):
                im=blank.copy()
                contour=np.rint(hull(surface(v),cam)).astype('int32')
                cv2.fillConvexPoly(im,contour,(185,163,148))
                # A larger supply holder must not displace the clipped shaft.
                if i==0:
                    cv2.circle(im,(1030,270),76,(188,170,160),-1)
                edges.append(outline_points(cv2.GaussianBlur(im,(19,19),3),i))
            result=fit(edges,cams)
            np.testing.assert_allclose(result['tip_ee_mm'],v[:3],atol=.3)
            self.assertAlmostEqual(result['tilt_deg'],np.rad2deg(np.arctan(
                np.linalg.norm(v[3:])/40)),delta=.6)

    def test_reject_multiple_seam_objects(self):
        from pin_silhouette import outline_points
        im=np.zeros((720,1280,3),np.uint8)
        im[35:90,-70:]=(190,165,145)
        im[120:180,-75:]=(190,165,145)
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            outline_points(im,0)

    def test_vertical_grips_and_holes(self):
        from registration import pin_pick_pose, vertical_pin_pose, skill_poses
        import sliding_table_teach as teach
        c=dict(NOMINAL,carriage=[385,192],stop=[401,336],handle=[386,-217],
               stop1=[369,336],stop2=[433,336],rail1=[568,-13],rail2=[568,51])
        for i,source in enumerate((teach.PIN_1,teach.PIN_2),1):
            before=source.copy()
            key=f'pin{i}'
            pick=pin_pick_pose(source)
            np.testing.assert_array_equal(source,before)
            np.testing.assert_allclose(pick[:2,1],source[:2,1]/np.linalg.norm(source[:2,1]))
            np.testing.assert_allclose(pick,PINS[key])
            self.assertLess(.065,source[2,3])
            step=skill_poses(key,c,np.zeros(2))
            np.testing.assert_allclose(step['pick'][:3,3]*1000,[*c[key],65])
            np.testing.assert_allclose(step['goal'][:3,3]*1000,[*c[f'rail{i}'],43])
            for t in (step['pick'],step['goal'],pick):
                np.testing.assert_allclose(t[:3,2],[0,0,-1])
                self.assertAlmostEqual(np.linalg.det(t[:3,:3]),1.)
        with self.assertRaises(ValueError):
            vertical_pin_pose(np.eye(4))

    def test_bad_eye(self):
        from pin_calibration import valid_pair
        frame=np.random.default_rng(1).integers(0,256,(720,2560,3),dtype=np.uint8)
        self.assertTrue(valid_pair(frame))
        for start in (0,1280):
            bad=frame.copy()
            bad[:,start:start+1280]=frame[0,start:start+1280]
            self.assertFalse(valid_pair(bad))

    def test_source_survey(self):
        plan=survey_path(parts_only=True)
        names=[n for n in route() if n=='home' or n in specs()]
        self.assertEqual(len(plan.steps),12)
        self.assertEqual(len(names),12)
        for name,step in zip(names,plan.steps):
            self.assertLessEqual(step.speed,.044)
            if name=='home':
                np.testing.assert_allclose(step.points[-1],s.HOME)

    def test_pin_only(self):
        rows={k:dict(v,rotation=np.eye(2),xy=NOMINAL) for k,v in specs().items()}
        xy,_=fuse_features(rows,{'parts':np.zeros(2)},True,PINS)
        check_area(xy)
        with self.assertRaises(ValueError):
            check_area(dict(pin1=xy['pin2'],pin2=xy['pin1']))
        for row in rows.values():
            if row['cycle']==2:
                row['xy']=dict(NOMINAL,pin1=[212,319])
        with self.assertRaises(ValueError):
            fuse_features(rows,{'parts':np.zeros(2)},True,PINS)

    def test_lift_only(self):
        for pin in PINS:
            plan=pickup(pin,NOMINAL)
            self.assertEqual([m.action for m in plan.steps if isinstance(m,s.Jaw)],['open','grasp'])
            self.assertEqual(plan.steps[-2].action,'grasp')
            self.assertAlmostEqual(plan.steps[-1].target[2,3]-plan.steps[-3].target[2,3],.1)
            self.assertLessEqual(plan.steps[0].speed,.011)
            self.assertLessEqual(plan.steps[-1].speed,.002)
            self.assertLessEqual(plan.steps[-2].speed,.0025)
            self.assertLess(preflight(plan)['peak_mm_s'],31)

    def test_correspondence(self):
        c=dict(np.load(CALIB/'output/stereo_calib.npz'))
        X=np.loadtxt(CALIB/'handeye_result/T_ee_cam.txt')
        for pick in PINS.values():
            p=np.array([[0,0,-pick[2,3]],[0,0,.008-pick[2,3]]])@pick[:3,:3]
            l,r=project(c,np.linalg.inv(X),p)
            rows=[dict(left=l,right=r) for _ in range(6)]
            fit=summarize(c,X,rows)
            np.testing.assert_allclose(fit['median_tip_ee_mm'],p[0]*1000,atol=.05)
            rows[-1]=dict(left=l,right=r+[0,10])
            with self.assertRaises(ValueError):
                summarize(c,X,rows)
