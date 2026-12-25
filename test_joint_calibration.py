"""No camera, controller or calibration files. Synthetic stereo tests."""
import unittest
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from cad_aperture import centers, rims, solve, project
from joint_calibration import (bundle, fit, mono_params, rectify, split, tf, vector,
                               grid, transform, project as stereo)
from pin_silhouette import cameras
from handeye_compare import retry_view
from handeye_fit import right_stripes


class TestJoint(unittest.TestCase):
    def test_stationary_stripe_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp)/'v15'
            retry = Path(tmp)/'v15_retry'
            first.mkdir()
            retry.mkdir()
            raw = np.zeros((720, 2560), np.uint8)
            raw[::2, :1280] = 180
            raw[:, 1280::2] = 180
            for i in range(3):
                cv2.imwrite(str(first/f'pair{i}.png'), raw)
            self.assertTrue(right_stripes(first))
            def state(t, dx=0.):
                m = np.eye(4)
                m[0, 3] = dx
                return dict(monotonic_ns=t, dq=[0.]*7, O_T_EE=m.tolist())
            (first/'state.json').write_text(json.dumps([state(1), state(5)]))
            (first/'times.json').write_text('[2,3,4]')
            session = dict(start_monotonic_ns=0, end_monotonic_ns=12)
            (retry/'state.json').write_text(json.dumps([state(6), state(10)]))
            self.assertEqual(retry_view(first, retry, session), retry)
            (retry/'state.json').write_text(json.dumps([state(6, .001), state(10, .001)]))
            with self.assertRaises(ValueError):
                retry_view(first, retry, session)
            raw[:, 1280:] = 100
            cv2.imwrite(str(first/'pair1.png'), raw)
            self.assertFalse(right_stripes(first))

    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.k = np.array([[1050., 0., 650.], [0., 1050., 450.], [0., 0., 1.]])
        d = np.array([[-.05, .02, .001, -.001, .004]])
        cls.c = rectify(dict(K1=cls.k, K2=cls.k, D1=d, D2=d, R=np.eye(3),
                             T=np.array([[-.12], [0.], [0.]])))
        cls.x = tf(np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]), [.03, .06, -.05])
        cls.b = tf(np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]]), [.35, 0., 0.])
        cls.obj = grid()

    def test_jacobian(self):
        mono = mono_params(self.k, self.c['D1'])
        x = np.r_[mono, mono, [.01, .02, -.01, -.12, .001, .002], vector(self.x),
                  vector(self.b), [.05, .04, -.02, .06, -.04, .45]]
        data = (self.obj, np.array([np.eye(4)]), np.zeros((1, 2, 54, 2)))
        j = bundle(x, *data, jac=True)
        for i, h in enumerate(np.eye(len(x))*1.e-6):
            fd = (bundle(x+h, *data)-bundle(x-h, *data))/2.e-6
            np.testing.assert_allclose(fd, j[:, i], atol=2.e-6, rtol=1.e-6)

    def test_three_groups(self):
        rng = np.random.default_rng(74)
        local = [transform(np.r_[rng.uniform(-.23, .23, 3), rng.uniform(.004, .119),
                                 rng.uniform(-.064, .025), rng.uniform(.41, .52)]) for _ in range(54)]
        for i in [17, 18, 35, 36, 53]:
            local[i] = local[0]
        e = np.stack([self.b@np.linalg.inv(m)@np.linalg.inv(self.x) for m in local])
        p = np.stack([stereo(self.c, m, self.obj) for m in local])
        with self.assertRaises(ValueError):
            split(np.stack([e[0]]*len(e)), p)
        train, held, home = split(e, p)
        self.assertEqual((36, 12, 6), tuple(map(len, (train, held, home))))
        p[held, :, :, 0] += 1.
        seed = dict(self.c, K1=self.k.copy(), K2=self.k.copy())
        seed['K1'][0, 0] += 8.
        seed['K2'][1, 1] -= 6.
        new, report = fit(seed, self.x@transform([0., .003, 0., .003, 0., 0.]), self.obj, e, p)
        np.testing.assert_allclose(new['K1'], self.k, atol=.02)
        np.testing.assert_allclose(new['K2'], self.k, atol=.02)
        np.testing.assert_allclose(report['ee_T_left_m'], self.x, atol=1.e-5)
        self.assertGreater(report['joint']['held']['rms_px'], .9)
        self.assertLess(report['joint']['home']['rms_px'], .01)
        self.assertFalse(report['absolute_accuracy_verified'])

    def test_plate(self):
        cams = cameras(self.c, self.x)
        pose = np.array([534., 16., 1.2, -.024])
        self.assertAlmostEqual(np.linalg.norm(np.diff(centers(pose), axis=0)), 64.)
        obs = []
        for h in [.26, .2, .15, .12]:
            ee = tf(np.diag([1., -1., -1.]), [.536, .015, h])
            obj = (rims(pose).reshape(-1, 3)-ee[:3, 3]*1000)@ee[:3, :3]
            edges = []
            for eye, cam in enumerate(cams):
                uv = project(cam, obj).reshape(2, 4, 2)
                mid = (uv+np.roll(uv, -1, axis=1))/2
                edges.append(mid[:, [2 if eye else 0, 1, 3]])
            obs.append((ee, np.stack(edges, axis=1)))
        found, p95 = solve(obs, cams, [536., 15., 0., 0.])
        np.testing.assert_allclose(found, pose, atol=1.e-6)
        self.assertLess(p95, 1.e-6)


if __name__ == '__main__':
    unittest.main()
