"""STYT 901 calibration. No device access. Distances in metres."""
from pathlib import Path
import hashlib
import numpy as np

PROFILE = Path(__file__).resolve().parent/'calibration/styt_20261225'
FILES = {'stereo_calib.npz': 'output/stereo_calib.npz',
         'T_ee_cam.txt': 'handeye_result/T_ee_cam.txt'}
ACTIVE = {'stereo_calib.npz': '85bc341acb4a3abc863f030f9206aeef2408cebb0e03da367f07c5852f978753',
          'T_ee_cam.txt': '5275e06e0b75ae7e0b7042f8453b0a1b8dd321601ee09f2e70f997c5f7623ad5'}
PREVIOUS = {'stereo_calib.npz': '9170cdfbe698fda48a1f03b8c18d6cee51b0add10b933c952771a15b717702a3',
            'T_ee_cam.txt': 'e0e1f1f17384df4acdc3ec644fe3f6fb47cd27739dd90bd66ac796f607e0ecad'}


def hashes(root, flat=False):
    return {name: hashlib.sha256((root/(name if flat else rel)).read_bytes()).hexdigest()
            for name, rel in FILES.items()}


def active():
    if hashes(PROFILE) != ACTIVE:
        raise ValueError('STYT stereo/hand-eye profile mismatch')
    return PROFILE


def snapshot(directory):
    h = hashes(directory, flat=True)
    if h not in (ACTIVE, PREVIOUS):
        raise ValueError('unknown or mixed STYT calibration')
    return 'styt_20261225' if h == ACTIVE else 'original'


def configure_ffs(ffs, file):
    """Update raw, rectified and derived values before any map is built."""
    with np.load(file, allow_pickle=False) as c:
        if tuple(c['image_size']) != (1280, 720):
            raise ValueError('wrong image size')
        values = {k: c[k].copy() for k in ('K1','K2','D1','D2','R','T','R1','R2','P1','P2')}
    p, q = values['P1'], values['P2']
    baseline = -float(q[0, 3]/q[0, 0])
    if not (all(np.isfinite(v).all() for v in values.values())
            and np.allclose(p[:, :3], q[:, :3]) and .11 < baseline < .13
            and np.isclose(baseline, np.linalg.norm(values['T']), atol=1e-7)
            and p[0, 0] > 0 and p[1, 1] > 0):
        raise ValueError('invalid rectification')
    for key, value in values.items():
        setattr(ffs, key, value)
    ffs.CALIB_W, ffs.CALIB_H = 1280, 720
    ffs.FX_RECT_ORI, ffs.FY_RECT_ORI = float(p[0, 0]), float(p[1, 1])
    ffs.CX_RECT_ORI, ffs.CY_RECT_ORI = float(p[0, 2]), float(p[1, 2])
    ffs.BASELINE = baseline


def configure_live_ffs(module):
    configure_ffs(module, active()/FILES['stereo_calib.npz'])
