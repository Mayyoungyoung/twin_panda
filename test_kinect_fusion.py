import unittest
import numpy as np
from kinect_fusion import (
    grid,
    proj,
    extrinsic,
    calibrate,
    lateral,
    combine,
    local_cut,
    holes,
    shaft,
    detect,
    paper,
)


class TestKinect(unittest.TestCase):
    def test_camera_pose_and_units(self):
        # A tilted target below a downward camera. Ground-truth translation in mm.
        obj = grid() * 1000
        x = np.array([360.0, 480.0, 319.5, 239.5, 2.45, 0.22, -0.2, -90.0, 70.0, 660.0])
        uv = proj(obj, x)
        fitted = calibrate(obj, uv)
        np.testing.assert_allclose(proj(obj, fitted), uv, atol=0.001)
        np.testing.assert_allclose(extrinsic(fitted), extrinsic(x), atol=0.001)
        self.assertGreater(np.linalg.inv(extrinsic(fitted))[2, 3], 0)

    def test_external_observes_only_one_axis(self):
        x = np.array([360.0, 480.0, 319.5, 239.5, 2.45, 0.22, -0.2, -90.0, 70.0, 660.0])
        h = np.array([25.0, 12.0, 0.0])
        v = h + [0, 0, 137]
        a, b = proj([h, v], x)
        screen = lateral(x, h, v, a, b)
        self.assertAlmostEqual(screen["observed_mm"], 0.0)
        screen["observed_mm"] = 3.0
        delta = np.array([2.0, -1.0])
        diff = combine(delta, screen, 3.0, 1.0) - delta
        n = screen["normal_base_xy"]
        self.assertAlmostEqual(diff @ np.array([-n[1], n[0]]), 0.0)
        self.assertAlmostEqual(diff @ n, 0.3)

    def test_brightness(self):
        for value in (210, 232):
            g = np.full((480, 640), value, np.uint8)
            g[370:376, 321:327] -= 32
            g[398:404, 358:364] -= 32
            g[245:276, 332:337] -= 40
            h = holes(g, local_cut(g[367:379, 318:330], 0.6))
            self.assertIsNotNone(h)
            self.assertIsNotNone(shaft(g, local_cut(g[249:274, 326:343], 0.5)))
            g[398:404, 358:364] = value
            self.assertIsNone(holes(g, value - 20))

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            local_cut(np.zeros((20, 20)), 0.5)
        with self.assertRaises(ValueError):
            detect(np.zeros((3, 480, 640, 3), np.uint8))
        with self.assertRaises(ValueError):
            paper(
                [np.zeros((720, 1280, 3))] * 2,
                [(np.zeros(3), np.zeros(3), np.eye(3), None)] * 2,
                np.eye(4),
                np.eye(4),
            )


if __name__ == "__main__":
    unittest.main()
