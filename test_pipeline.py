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

    def test_speed_and_release(self):
        s.cv2.setNumThreads(1)
        lib=s.load_driver()
        for stage,profile in map_program(self.entry).items():
            data=s.localize(stage,s.ARCHIVE[stage],s.read(s.REF))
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
