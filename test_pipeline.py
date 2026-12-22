"""Run on 901 with python3 -m unittest -v. No robot connections."""
import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from skills import PARTS, STAGES, map_program, upper_only, limit, validated, digest
from vision import station as s, survey_path, check_start, START_SAMPLES
from execute import check_plan


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.entry=dict(proposal=dict(order=list(PARTS), choices={
            k:dict(speed=.02,transport_mode='held_insert') for k in PARTS}))

    def test_bad_speed(self):
        for x in [0,-1,np.inf,np.nan]:
            self.entry['proposal']['choices']['handle']['speed']=x
            with self.assertRaises(ValueError):
                map_program(self.entry)

    def test_start_torque(self):
        def state(t):
            return SimpleNamespace(robot_mode='kIdle',q=s.HOME,dq=np.zeros(7),
                                   O_F_ext_hat_K=[0,0,0,*t])
        hand=SimpleNamespace(is_grasped=False)
        rows=[state([0,0,1.79])]*START_SAMPLES
        self.assertAlmostEqual(check_start(rows,hand),1.79)
        for t in ([1.8,0,0],[1.3,1.3,0],[np.nan,0,0]):
            rows[17]=state(t)
            with self.assertRaises(RuntimeError):
                check_start(rows,hand)

    def test_order(self):
        self.entry['proposal']['order'].reverse()
        with self.assertRaises(ValueError):
            map_program(self.entry)

    def test_stereo_different_calibrations(self):
        from repeatability import compare
        with tempfile.TemporaryDirectory() as folder:
            first,second=Path(folder)/'before',Path(folder)/'after'
            for path in [first,second]:
                path.mkdir()
                (path/'T_ee_cam.txt').write_text('same')
                (path/'stereo_calib.npz').write_text(path.name)
            with self.assertRaisesRegex(ValueError,'calibration changed'):
                compare(first,second)

    def test_upper(self):
        upper_only(s)
        with self.assertRaises(RuntimeError):
            upper_only(SimpleNamespace(UPPER_ONLY=True,levels=lambda _: [70,43,31]))

    def test_survey(self):
        plan=survey_path()
        self.assertTrue(all(isinstance(m,s.Motion) and m.speed<=.022 for m in plan.steps))

    def test_no_archived_handoff(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            for name,obj in [('scene',{'live':False}),('request',{}),('layout',{}),
                             ('selected',{'entry':self.entry})]:
                (d/(name+'.json')).write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                validated(d,d/'selected.json')

    def test_jaw(self):
        for v in [s.Jaw('release',.1,.004),s.Jaw('grasp',.02,.003,12)]:
            with self.assertRaises(ValueError):
                limit(v,s,{})

    def test_spent_checkpoint(self):
        from execute import checkpoint
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            (root/'resume_stop').mkdir()
            with self.assertRaisesRegex(RuntimeError,'already consumed'):
                checkpoint(root,{})

    def test_old_paths_rejected(self):
        from execute import deny_old_vision
        for name in ('/runtime/anchors/image.png','/home/user/sliding_table_runs/pair0.png',
                     'sliding_table_stop_reference.npz','sliding_table_pin1.npz'):
            with self.assertRaises(RuntimeError):
                deny_old_vision('open',(name,))
        deny_old_vision('open',('runs/run/camera/parts/pair0.png',))

    def test_stereo_median(self):
        from unittest.mock import patch
        from repeatability import shared_shift
        with tempfile.TemporaryDirectory() as folder:
            a,b=Path(folder)/'a',Path(folder)/'b'
            for path in (a,b):
                path.mkdir()
                for name in ('T_ee_cam.txt','stereo_calib.npz'):
                    (path/name).touch()
            posts=(np.zeros((2,4,2)),None,np.ones((2,4),bool))
            errors=np.zeros((3,2,2))
            errors[1,:,0]=2.
            def burst(path,*args):
                return None,(errors if path==b else np.zeros_like(errors)),None
            with patch('repeatability.features',return_value=posts),patch('repeatability.measure_burst',burst):
                self.assertEqual(shared_shift(a,b)['max_pin_residual_px'],0.)
                errors[2,:,0]=.86
                with self.assertRaises(ValueError):
                    shared_shift(a,b)

    def test_speed_and_release(self):
        from registration import report,skill_poses
        from near import empty_path
        c=dict(carriage=[385.,192.],handle=[386.,-217.],pin1=[213.,318.],pin2=[212.,198.],
               rail=[568.,19.],rail1=[536.,19.],rail2=[600.,19.],
               stop=[401.,336.],stop1=[401.,304.],stop2=[401.,368.])
        s.cv2.setNumThreads(1)
        lib=s.load_driver()
        for stage,profile in map_program(self.entry).items():
            data=(dict(stage=stage,report=report(c),locator_fit={}) if stage in ('stop','carriage')
                  else skill_poses(stage,c,np.zeros(2)))
            if stage in ('stop','pin1'):
                empty,n,hover=empty_path(data)
                self.assertTrue(all(isinstance(m,s.Motion) for m in empty.steps))
                self.assertEqual(len(empty.steps),2*n)
                check_plan(empty,profile,lib)
                for m in empty.steps:
                    self.assertLess(m.seconds(m.points[0]),100)
            plan=s.complete(data)
            count,seconds=check_plan(plan,profile,lib)
            print(stage,count,seconds)
            for step in plan.steps:
                if isinstance(step,s.Motion):
                    self.assertLess(step.seconds(step.points[0]),100)
                    if step.linear_time is not None:
                        origin=s.kinematics(step.points[0])[0]
                        distance=np.linalg.norm(origin[:3,3]-step.target[:3,3])
                        self.assertLessEqual(distance,step.linear_time*.01+1e-8)
            if stage.startswith('pin'):
                place,jaw,retreat,home=plan.steps[-4:]
                self.assertAlmostEqual(place.target[2,3],.043)
                self.assertEqual(jaw.action,'release')
                self.assertGreater(retreat.target[2,3],place.target[2,3])
                np.testing.assert_allclose(home.points[-1],s.HOME)


if __name__=='__main__':
    unittest.main()
