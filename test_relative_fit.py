import unittest
import numpy as np
from relative_check import relative,regression
from relative_fit import rim


class RelativeTests(unittest.TestCase):
    def test_reject_partial_or_disagreeing_measurements(self):
        from hover_report import consistency_gate
        def trial(x):
            return dict(estimate=dict(hole_minus_tip_xy_mm=[x,0],scatter_mm=.02,
                                       slope_sensitivity_mm=.10),
                        tips=[dict(shaft_to_tip_unit=[0.,0.,1.])]*3)
        rows=[trial(.1) for _ in range(4)]
        self.assertEqual(consistency_gate(rows),'requires independent verification')
        self.assertIn('incomplete',consistency_gate(rows[:3]+[dict(errors=['bad edge'])]))
        self.assertIn('inconsistent',consistency_gate(rows[:3]+[trial(-.25)]))
        self.assertIn('outside',consistency_gate([trial(.4)]*4))
        rows[0]['tips'][0]['shaft_to_tip_unit']=[.06,0,.9982]
        self.assertIn('orientation',consistency_gate(rows))

    def test_geometry(self):
        rows=[]
        for z in [260,200,150,120,200]:
            ee=np.diag([1.,-1.,-1.,1.])
            ee[2,3]=z/1000
            rows.append(dict(ee=ee,holes=[dict(center=[531+.03*z,18-.005*z,0])]))
        model=regression(rows)
        self.assertLess(model['max_holdout_mm'],1e-8)
        rows[-1]['holes'][0]['center'][0]+=1
        with self.assertRaises(ValueError):
            regression(rows)
        ee[2,3]=.12
        for bias in ([0,0,0],[3,-5,1]):
            tips=[dict(tip_ee_mm=np.add([0,0,60],bias),shaft_to_tip_unit=[0,0,1])]*3
            frame=dict(ee_mm=np.add([2.8,-1.7,120],bias))
            item=dict(ee=ee,holes=[dict(frames=[frame]*3)])
            d=relative(item,tips,model)
            np.testing.assert_allclose(d['hole_minus_tip_xy_mm'],[1.,2.])
            tips[1]=dict(tips[0],tip_ee_mm=[5,2,63])
            with self.assertRaises(ValueError):
                relative(item,tips,model)

    def test_blank_rejected(self):
        with self.assertRaises(ValueError):
            rim(np.full((720,1280,3),170,dtype=np.uint8),[690,300],4.,0)
