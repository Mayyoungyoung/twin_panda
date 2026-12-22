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
        rows=[state([0,0,2.79])]*START_SAMPLES
        self.assertAlmostEqual(check_start(rows,hand),2.79)
        for t in ([2.8,0,0],[2.,2.,0],[np.nan,0,0]):
            rows[17]=state(t)
            with self.assertRaises(RuntimeError):
                check_start(rows,hand)

    def test_order(self):
        self.entry['proposal']['order'].reverse()
        with self.assertRaises(ValueError):
            map_program(self.entry)

    def test_handoff_is_single_use(self):
        from skills import verify_stop_handoff
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            for marker in ('after_stop','robot/pin1','robot/STOP','closeout/STOP'):
                flag=d/marker
                flag.parent.mkdir(exist_ok=True)
                flag.touch()
                with self.assertRaisesRegex(RuntimeError,'already used'):
                    verify_stop_handoff(d,{})
                flag.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_stop_handoff(d,{})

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
        self.assertTrue(all(isinstance(m,s.Motion) and m.speed<=.132 for m in plan.steps))
        self.assertAlmostEqual(max(m.speed for m in plan.steps),.132)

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

    def test_survey_layout(self):
        from vision import schedule,route
        self.assertEqual(set(schedule()),set(route())-{'home'})
        self.assertEqual(len(schedule()),27)
        for area in ('parts','rail','handle'):
            views=[v for v in schedule().values() if v['region']==area]
            self.assertEqual(len(views),9)
            self.assertEqual(sum(v['cross'] for v in views),3)
            self.assertGreater(np.ptp([v['xyz'][2] for v in views]),.03)

    def test_old_paths_rejected(self):
        from execute import deny_old_vision
        for name in ('/dev/video0','runs/test/camera/parts/pair0.png','/runtime/anchors/image.png','/home/user/sliding_table_runs/pair0.png',
                     'sliding_table_stop_reference.npz','sliding_table_pin1.npz'):
            with self.assertRaises(RuntimeError):
                deny_old_vision('open',(name,))
        deny_old_vision('open',('runs/run/sync.json',))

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

    def test_camera_bias_fit(self):
        from fusion import assemble_scene
        from vision import schedule
        c=dict(carriage=[385.,192.],handle=[386.,-217.],pin1=[213.,318.],pin2=[212.,198.],
               rail1=[536.,19.],rail2=[600.,19.],stop1=[401.,304.],stop2=[401.,368.],wipe=[244.,-134.])
        for i,p in enumerate([[521.77,3.77],[521.77,34.23],[614.23,3.77],[614.23,34.23]]):
            c['post'+str(i)]=p
        keys={'parts':['carriage','pin1','pin2','stop1','stop2'],
              'rail':['rail1','rail2','post0','post1','post2','post3'],'handle':['handle','wipe']}
        rows={}
        for name,v in schedule().items():
            R=np.array([[0.,-1.],[1.,0.]]) if v['cross'] else np.eye(2)
            xy={key:c[key]+R@[5.,-2.] for key in keys[v['region']]}
            rows[name]=dict(**v,xy=xy,rotation=R,rectangle=dict(yaw_deg=-2.))
        poses,fixture,report=assemble_scene(rows,True)
        for value in report['bias_mm'].values():
            np.testing.assert_allclose(value,[5,-2])
        np.testing.assert_allclose(poses['guide_base'],[568,111,90])
        np.testing.assert_allclose(poses['carriage'],[385,192,-2])
        rows['r1_parts_cross']['xy'].pop('pin1')
        assemble_scene(rows,True)
        bad=rows['r1_parts_right']['xy'].pop('pin1')
        with self.assertRaisesRegex(ValueError,'insufficient'):
            assemble_scene(rows,True)
        rows['r1_parts_right']['xy']['pin1']=bad
        for v in rows.values():
            if v['cycle']==3 and v['region']=='parts':
                v['xy']['pin2']+=[1.,0.]
        with self.assertRaisesRegex(ValueError,'drift'):
            assemble_scene(rows,True)

    def test_arm_only_scale(self):
        profile=map_program(self.entry)['stop']
        self.assertAlmostEqual(profile['transit_m_s'],.064)
        self.assertEqual(profile['contact_m_s'],.0034)
        self.assertEqual(profile['jaw_m_s'],.005)
        self.assertAlmostEqual(profile['joint_fraction'],.1408)

    def test_audit_rejects_degenerate_geometry(self):
        from pose_audit import fit,compare
        with self.assertRaisesRegex(ValueError,'three survey passes'):
            compare({},[])
        row=('rail1',1,'rail',np.zeros(2),np.zeros((2,6)),'view')
        with self.assertRaisesRegex(ValueError,'insufficient multi-view'):
            fit([row,row])

    def test_audit_known_scale(self):
        from pose_audit import fit
        rng=np.random.default_rng(123)
        rows=[]
        expected=np.array([8.,-1.,.02,-.003,1-64./63.5,.006])
        for i in range(10):
            a=rng.normal(size=(2,6))
            for name,x in [('stop1',0.),('stop2',63.5)]:
                rows.append((name,i,'parts',np.array([x,0.])+a@expected,a,i))
        np.testing.assert_allclose(fit(rows),expected,atol=1e-9)

    def test_outward_axis_is_away_from_guide_center(self):
        from pose_audit import outward_axis
        scene=dict(fixture=dict(along=[.6,.8],center_mm=[2,3]),
                   poses_base_mm_deg=dict(guide_base=[8,11,53.13]))
        np.testing.assert_allclose(outward_axis(scene),[-.6,-.8])
        for invalid in ([-.6,-.8],[0.,0.],[np.nan,1.]):
            scene['fixture']['along']=invalid
            with self.assertRaises(ValueError):
                outward_axis(scene)

    def test_marginal_resample(self):
        from frozen_skills import settled_stop
        from unittest.mock import patch
        def reading(z=.225,f=.4,x=.25):
            return dict(held=True,width=.0235,wrench=[0,0,f,0,0,0],delta_mm=[x,.4,z])
        first=reading()
        with patch.object(s,'sleep',lambda _: None):
            for value in [reading(),reading(.21,-1),reading(.21,x=.9),reading(.10)]:
                self.assertIs(settled_stop(first,lambda:value),first)
            for value in [reading(.27),reading(.225,-1.),reading(.225,x=10)]:
                self.assertIs(settled_stop(value,lambda:self.fail('hard trip')),value)
            last=reading(.21)
            seq=iter([reading(.21),reading(.21),last])
            self.assertIs(settled_stop(first,lambda:next(seq)),last)
            seq=iter([reading(.21),reading(.21),reading()])
            self.assertIs(settled_stop(first,lambda:next(seq)),first)

    def test_stereo_shared_radius_preserves_epipolar_check(self):
        import cv2
        from fusion import common_rim,View
        def disk(x,y):
            a=np.zeros((200,200,3),np.uint8)
            cv2.circle(a,(x,y),18,(245,245,245),-1,cv2.LINE_AA)
            return a
        view=SimpleNamespace(images=[disk(120,100),disk(80,101)],
                             project=lambda xyz,i:(np.array([120-40*i,100]),2.),
                             fb=10000,point=lambda a,b:np.r_[a,b])
        view.reconstruct=lambda a,b:View.reconstruct(view,a,b)
        hit=common_rim(view,'pin1')[0]
        np.testing.assert_allclose(hit['image_xy'],[[120,100],[80,101]],atol=.15)
        view.images[1]=disk(80,106)
        with self.assertRaises(ValueError):
            common_rim(view,'pin1')

    def test_limit_applied_once(self):
        profile=map_program(self.entry)['stop']
        q=np.array(s.HOME)
        for duration in (None,20.):
            m=s.Motion(np.stack([q,q]),s.kinematics(q)[0],.001,duration)
            limit(m,s,profile)
            first=(m.speed,m.linear_time)
            limit(m,s,profile)
            self.assertEqual((m.speed,m.linear_time),first)

    def test_copy_does_not_renew_survey(self):
        from datetime import datetime
        import hashlib
        from skills import check_survey_age
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'run.json'
            start=datetime(2026,1,2,3,4,5)
            path.write_text(json.dumps(dict(run='survey',status='complete',
                start=start.strftime('%Y%m%d_%H%M%S_%f'),start_monotonic_ns=1,
                end_monotonic_ns=300_000_000_001)))
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            end=start.timestamp()+300
            check_survey_age(path,sha,end+3599)
            for now in [end-1,end+3600]:
                with self.assertRaisesRegex(RuntimeError,'expired'):
                    check_survey_age(path,sha,now)
            path.write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'changed'):
                check_survey_age(path,sha,end)

    def test_speed_and_release(self):
        from frozen_skills import complete
        s.cv2.setNumThreads(1)
        lib=s.load_driver()
        for stage,profile in map_program(self.entry).items():
            plan=complete(fixture_data()[stage])
            count,seconds=check_plan(plan,profile,lib)
            print(stage,count,seconds)
            for step in plan.steps:
                if isinstance(step,s.Motion):
                    self.assertLess(step.seconds(step.points[0]),100)
                    if step.linear_time is None:
                        q0,q1=step.points
                        v=(q1-q0)/step.seconds(q0)
                        self.assertLessEqual(np.max(abs(v))*1.875/.4,1.700001)
                        for q in np.linspace(q0,q1,101):
                            self.assertLessEqual(np.linalg.norm(s.kinematics(q)[1][:3]@v),.200001)
                        previous=step.speed
                        limit(step,s,profile)
                        self.assertAlmostEqual(previous,step.speed)
                    else:
                        origin=s.kinematics(step.points[0])[0]
                        distance=np.linalg.norm(origin[:3,3]-step.target[:3,3])
                        self.assertLessEqual(distance,step.linear_time*.064+1e-8)
                        if step._taught_timing[0]<=.002:
                            self.assertLessEqual(distance,step.linear_time*profile['contact_m_s']+1e-8)
            if stage.startswith('pin'):
                place,jaw,retreat,home=plan.steps[-4:]
                self.assertAlmostEqual(place.target[2,3],.043)
                self.assertEqual(jaw.action,'release')
                self.assertGreater(retreat.target[2,3],place.target[2,3])
                np.testing.assert_allclose(home.points[-1],s.HOME)


    def test_without_camera(self):
        from unittest.mock import patch
        from frozen_skills import perform
        from execute import block_camera
        with tempfile.TemporaryDirectory() as out:
            hand=SimpleNamespace(is_grasped=False,width=.06)
            run=SimpleNamespace(q=np.array(s.HOME),root=Path(out),stage='',auto=True,
                feedback=[],rec=SimpleNamespace(hand=SimpleNamespace(read_once=lambda:hand)))
            run.current=lambda:(run.q,s.kinematics(run.q)[0])
            events=[]
            def play(plan):
                for m in plan.steps:
                    if isinstance(m,str):
                        run.stage=m
                    elif isinstance(m,s.Motion):
                        np.testing.assert_allclose(m.points[0],run.q,atol=.005)
                        run.q=m.points[-1]
                    else:
                        hand.is_grasped=m.action=='grasp'
                        hand.width=hand.width+m.width if m.action=='release' else m.width
                        if hand.is_grasped:
                            hand.width=dict(stop=.02352,pin1=.01674,pin2=.01674).get(stage,m.width)
                        if m.action=='release':
                            events.append((stage,run.current()[1][2,3]))
            def feedback(run,sensor,label,holding):
                self.assertEqual(holding,hand.is_grasped)
                return dict(step=0,width=hand.width,measured=run.current()[1],
                            delta_mm=np.zeros(3),wrench=np.zeros(6))
            run.play=play
            with patch.object(s,'capture',block_camera),patch.object(s,'feedback',feedback),patch.object(s,'sleep',lambda _:None):
                for stage,data in fixture_data().items():
                    (run.root/stage).mkdir()
                    perform(run,None,data)
                    s.check_home(run)
            self.assertEqual([x[0] for x in events],list(STAGES))
            np.testing.assert_allclose([events[2][1],events[3][1]],[.043,.043],atol=1e-6)


def fixture_data():
    from registration import stage_data
    return stage_data(dict(poses_base_mm_deg=dict(carriage=[385.,192.,-2.],
        handle=[386.,-217.,0],pin_right=[213.,318.,0],pin_left=[212.,198.,0],
        guide_base=[568.,111.,90.],end_stop=[401.,336.,0.]),
        fixture=dict(center_mm=[568.,19.],residual_mm=[0.]*6)))


if __name__=='__main__':
    unittest.main()
