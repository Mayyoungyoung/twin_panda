"""Offline upper plate registration. Reads fresh empty-hole survey files only."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from relative_fit import burst, cameras, load, observe, project, setup
from relative_check import VIEWS
from station_calibration import FILES, hashes

# 03_end_stop.stl (mm), top of plate z=36, square rims x=+/-4,
# y=-36..-28 and +28..+36. Local +Y of part is approximately +X of base.
PITCH = 64.
HALF = 4.
LEVELS = (260, 200, 150, 120, 200)


def centers(pose):
    x, y, z, yaw = pose
    u = np.array([np.cos(yaw), np.sin(yaw), 0.])
    return np.array([x, y, z]) + np.outer([0., PITCH], u)


def rims(pose):
    mid = centers(pose)
    u = (mid[1]-mid[0])/PITCH
    v = np.array([-u[1], u[0], 0.])
    # In the upright rig image +u points down and +v points right.
    return mid[:, None, :] + HALF*np.array([-u-v, u-v, u+v, -u+v])


def residual(pose, observations, cams):
    corners = rims(pose).reshape(-1, 3)
    errors = []
    for ee, points in observations:
        obj = (corners-ee[:3, 3]*1000)@ee[:3, :3]
        for eye, cam in enumerate(cams):
            uv = project(cam, obj).reshape(2, 4, 2)
            # Near lip in each camera plus the two edges normal to the pitch axis.
            ids = [2 if eye else 0, 1, 3]
            a = uv[:, ids]
            ab = np.roll(uv, -1, axis=1)[:, ids]-a
            n = ab[:, :, ::-1]*[1, -1]
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            errors.append(np.sum((points[:, eye]-a)*n, axis=-1))
    return np.asarray(errors).ravel()


def solve(observations, cams, seed):
    out = least_squares(residual, seed, args=(observations, cams), loss='soft_l1',
                        f_scale=1., x_scale='jac')
    if not (out.success and np.isfinite(out.x).all() and abs(out.x[3]) < .15
            and np.linalg.norm(out.x[:3]-[536, 15, 1]) < 13):
        raise ValueError('unexpected seated plate geometry')
    return out.x, float(np.percentile(abs(out.fun), 95))


def measure(root, cams):
    run = load(root/'run.json')
    if run['status'] != 'complete' or run['run'] != 'seated_holes':
        raise ValueError('complete empty aperture survey required')
    last = run['start_monotonic_ns']
    rows, obs, estimates = [], [], []
    for name, level in zip(VIEWS, LEVELS):
        folder = root/name
        start, end = load(folder/'state.json')
        times = load(folder/'times.json')
        if not (len(times) == 3 and last < start['monotonic_ns'] <= times[0] < times[1]
                < times[2] <= end['monotonic_ns'] < run['end_monotonic_ns']):
            raise ValueError('invalid survey order')
        last = end['monotonic_ns']
        # Check independent holes before imposing the nominal pitch.
        row = burst(folder, cams)
        ee = np.array(row['ee'])
        if abs(ee[2, 3]*1000-level) > 1. or ee[0, 0] < .99 or ee[2, 2] > -.999:
            raise ValueError('unexpected inspection pose')
        frames = []
        for i in range(3):
            pair = cv2.imread(str(folder/f'pair{i}.png'))
            frames.append([observe(pair, cams, ee, h, edge_points=True) for h in range(2)])
        obs.append((ee, np.median(frames, axis=0)))
        raw = np.array([h['center'] for h in row['holes']])
        x, p95 = solve(obs[-1:], cams, np.r_[raw[0], 0.])
        estimates.append(x)
        rows.append(dict(view=name, raw_pitch_mm=row['pitch_mm'], raw_centers_mm=raw.tolist(),
                         fitted_centers_mm=centers(x).tolist(), edge_p95_px=p95))
    # Reserve back200 for repeatability. Never count it as a fifth distance.
    pooled, p95 = solve(obs[:4], cams, np.median(estimates[:4], axis=0))
    for i, row in enumerate(rows):
        others = [v for j, v in enumerate(obs[:4]) if LEVELS[j] != LEVELS[i]]
        leave, _ = solve(others, cams, np.median([x for j, x in enumerate(estimates[:4])
                                                 if LEVELS[j] != LEVELS[i]], axis=0))
        delta = centers(leave)-centers(estimates[i])
        row['held_xy_mm'] = np.linalg.norm(delta[:, :2], axis=1).tolist()
    worst = max(max(row['held_xy_mm']) for row in rows)
    repeat = np.linalg.norm((centers(estimates[1])-centers(estimates[-1]))[:, :2], axis=1)
    return dict(views=rows, pooled_centers_mm=centers(pooled).tolist(),
                yaw_deg=float(np.degrees(pooled[3])), pooled_edge_p95_px=p95,
                repeat_xy_mm=repeat.tolist(), max_held_xy_mm=worst,
                within_xy_repeatability_target=bool(worst < .5 and max(repeat) < .5))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(root, candidate, original=None):
    folder = root/'holes'
    report = load(candidate/'joint_report.json')
    file = candidate/'joint_stereo.npz'
    if report['stereo_sha256'] != digest(file):
        raise ValueError('different candidate file')
    hand = np.array(report['ee_T_left_m'])
    new = cameras(dict(np.load(file)), hand)
    if hashes(folder, flat=True) == report['source_sha256']:
        old = setup(folder)
    else:
        # Surveys after activation contain the new pair. Compare against the
        # original calibration only, never fetch any older survey frames.
        original = original or Path.home()/'calibration/code'
        if (digest(folder/'stereo_calib.npz') != report['stereo_sha256']
                or not np.array_equal(np.loadtxt(folder/'T_ee_cam.txt'), hand)
                or hashes(original) != report['source_sha256']):
            raise ValueError('different calibration files')
        old = cameras(dict(np.load(original/FILES['stereo_calib.npz'])),
                      np.loadtxt(original/FILES['T_ee_cam.txt']))
    results = dict(observations_only=True, absolute_accuracy_verified=False,
                   calibration_sessions=report['sessions'], survey=root.name)
    for label, cams in [('original', old), ('joint', new)]:
        try:
            results[label] = measure(folder, cams)
        except ValueError as ex:
            results[label] = dict(rejected=str(ex))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--original', type=Path, help='original calibration root for new surveys')
    args = parser.parse_args()
    data = compare(args.survey, args.candidate, args.original)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
    for label in ('original', 'joint'):
        print(label, data[label].get('rejected', 'max held XY mm'), data[label].get('max_held_xy_mm'))
    if any('rejected' in data[label] for label in ('original', 'joint')):
        raise SystemExit('Incomplete comparison. See rejection reason in report.')
