"""Offline stereo + robot/eye bundle adjustment. Never installs calibration."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from handeye_compare import load, views, rectification_error, refit_stereo, split_end
from handeye_fit import grid, local_board, observe, project, tf, transform, vector

SIZE = (1280, 720)
# Relative weights for the image and robot constraints, not accuracy claims.
PIXEL_SCALE = .2
POSE_SCALE_M = .001


def read_sessions(roots):
    if len(roots) not in (2, 3) or len({r.resolve() for r in roots}) != len(roots):
        raise ValueError('distinct fixed-board sessions required')
    first = roots[0]
    prior = np.loadtxt(first/'T_ee_cam.txt')
    calib = dict(np.load(first/'stereo_calib.npz'))
    gauges = load(first, 'gauges')
    poses, pixels = [], []
    last = 0
    for profile, root in zip(('center', 'offset', 'wide'), roots):
        status = load(root, 'run')['status']
        if len(roots) == 3:
            if load(root, 'profile') != profile:
                raise ValueError('need center, offset, wide sessions in order')
            if status != 'complete':
                split_end(root)
        for file in ('T_ee_cam.txt', 'stereo_calib.npz'):
            if (root/file).read_bytes() != (first/file).read_bytes():
                raise ValueError('camera calibration changed')
        if load(root, 'gauges') != gauges or load(root, 'run')['start_monotonic_ns'] <= last:
            raise ValueError('check gauges and session order')
        frames = views(root)
        for f in frames:
            e, p = observe(f)
            if load(f, 'times')[0] <= last:
                raise ValueError('capture order')
            last = load(f, 'times')[-1]
            if f.name in ('start', 'end', 'start_retry', 'end_retry') and poses:
                if (not np.allclose(e, poses[0], atol=.003, rtol=0)
                        or np.linalg.norm(p-pixels[0], axis=-1).max() > 3):
                    raise ValueError('board or HOME changed between captures')
            poses.append(e)
            pixels.append(p)
        if status == 'complete' or len(roots) == 3:
            end = load(root, 'run')['end_monotonic_ns'] if status == 'complete' else split_end(root)
            if last >= end:
                raise ValueError('capture after session')
            last = end
    return calib, prior, grid(*gauges), np.stack(poses), np.stack(pixels)


def split(e, p):
    if (len(e) not in (36, 54) or e.shape != (len(e), 4, 4)
            or p.shape != (len(e), 2, 54, 2)
            or not np.isfinite(e).all() or not np.isfinite(p).all()
            or not np.all((p > 0) & (p < SIZE))):
        raise ValueError('invalid pose or corners')
    offsets = np.arange(0, len(e), 18)[:, None]
    train, held, home = [(offsets + ids).ravel() for ids in
                         (np.arange(1, 13), np.arange(13, 17), [0, 17])]
    axes = np.array([vector(m@np.linalg.inv(e[0]))[:3] for m in e[train]])
    span = np.ptp(p[train], axis=(0, 2))
    if np.linalg.svd(axes, compute_uv=False)[1] < .25 or np.any(span < [460, 300]):
        raise ValueError('insufficient independent tilts or image coverage')
    return train, held, home


def mono_params(k, d):
    return np.r_[k[0, 0], k[1, 1], k[0, 2], k[1, 2], d.reshape(5)]


def unpack(x):
    out = {}
    for i, a in [('1', x[:9]), ('2', x[9:18])]:
        fx, fy, cx, cy = a[:4]
        out['K'+i] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        out['D'+i] = a[4:9].reshape(1, 5)
    out['R'] = transform(x[18:24])[:3, :3]
    out['T'] = x[21:24].reshape(3, 1)
    return out


def apply_pose(v, points):
    # d(Rp+t)/d(rotation vector, translation), one 3x6 block per point.
    r, dr = cv2.Rodrigues(v[:3])
    jac = np.empty((len(points), 3, 6))
    jac[:, :, :3] = np.einsum('kij,nj->nik', dr.reshape(3, 3, 3), points)
    jac[:, :, 3:] = np.eye(3)
    return points@r.T+v[3:6], r, jac


def bundle(x, obj, poses, pixels, jac=False):
    """Unknowns: both lenses, R/L, EE/L, base/board, one L/board per exposure.

    Local poses allow a soft fixed-board constraint. Treating every robot pose
    as exact can incorrectly explain robot errors through lens distortion.
    """
    c = unpack(x)
    board, _, jb = apply_pose(x[30:36], obj)
    n = len(obj)
    result = np.zeros((len(poses), 7*n, len(x))) if jac else np.empty((len(poses), 7*n))
    for i, (ee, uv) in enumerate(zip(poses, pixels)):
        col = slice(36+6*i, 42+6*i)
        left, _, jl = apply_pose(x[col], obj)
        right, r, jr = apply_pose(x[18:24], left)
        for eye, points in enumerate((left, right)):
            j = str(eye+1)
            if np.min(points[:, 2]) <= 0:
                raise ValueError('invalid camera depth')
            pix, jp = cv2.projectPoints(points, np.zeros(3), np.zeros(3), c['K'+j], c['D'+j])
            rows = slice(eye*2*n, (eye+1)*2*n)
            if jac:
                result[i, rows, eye*9:eye*9+9] = jp[:, 6:15]/PIXEL_SCALE
                dp = jp[:, 3:6].reshape(n, 2, 3)/PIXEL_SCALE
                if eye:
                    result[i, rows, 18:24] = (dp@jr).reshape(-1, 6)
                    dp = dp@r
                result[i, rows, col] = (dp@jl).reshape(-1, 6)
            else:
                result[i, rows] = (pix[:, 0]-uv[eye]).ravel()/PIXEL_SCALE
        wrist, rx, jx = apply_pose(x[24:30], left)
        re = ee[:3, :3]
        if jac:
            result[i, 4*n:, 24:30] = (re@jx).reshape(-1, 6)/POSE_SCALE_M
            result[i, 4*n:, 30:36] = -jb.reshape(-1, 6)/POSE_SCALE_M
            result[i, 4*n:, col] = (re@rx@jl).reshape(-1, 6)/POSE_SCALE_M
        else:
            result[i, 4*n:] = (wrist@re.T+ee[:3, 3]-board).ravel()/POSE_SCALE_M
    return result.reshape(-1, len(x)) if jac else result.ravel()


def initialize(c, X, obj, E, P, train):
    # Fit lenses independently, then the baseline. No held-out pixels here.
    seed = dict(c)
    for j in ('1', '2'):
        _, k, d, _, _ = cv2.calibrateCamera(
            [obj.astype('f')]*len(train), [p.astype('f') for p in P[train, int(j)-1]],
            SIZE, c['K'+j].copy(), c['D'+j].reshape(1, 5).copy(),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS)
        seed['K'+j], seed['D'+j] = k, d
    seed = refit_stereo(seed, obj, P, train)
    local = [local_board(seed, obj, p) for p in P[train]]
    return np.concatenate([mono_params(seed['K1'], seed['D1']), mono_params(seed['K2'], seed['D2']),
                           vector(tf(seed['R'], seed['T'])), vector(X),
                           vector(E[train[0]]@X@local[0]), *map(vector, local)])


def rectify(c):
    r, t = c['R'], c['T'].ravel()
    u, v, w = t
    essential = np.array([[0, -w, v], [w, 0, -u], [-v, u, 0]])@r
    f = np.linalg.inv(c['K2']).T@essential@np.linalg.inv(c['K1'])
    rect = cv2.stereoRectify(c['K1'], c['D1'], c['K2'], c['D2'], SIZE, r, t,
                             flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    return dict(c, **dict(zip(('R1', 'R2', 'P1', 'P2', 'Q', 'roi1', 'roi2'), rect)),
                image_size=np.array(SIZE), baseline=np.array([np.linalg.norm(t)]), E=essential, F=f)


def score(c, X, B, obj, E, P, ids):
    err, delta = [], []
    for i in ids:
        pred = project(c, np.linalg.inv(E[i]@X)@B, obj)
        err.append(np.linalg.norm(pred-P[i], axis=-1))
        check = E[i]@X@local_board(c, obj, P[i])
        delta.append(1000*(check[:3, 3]-B[:3, 3]))
    dist = np.linalg.norm(np.array(delta)[:, :2], axis=1)
    return dict(indices=ids.tolist(), delta_mm=np.array(delta).tolist(),
                xy_rms_mm=float(np.sqrt(np.mean(dist**2))), xy_max_mm=float(dist.max()),
                rms_px=float(np.sqrt(np.mean(np.square(err)))),
                vertical=rectification_error(c, P, ids))


def fit(c, X, obj, E, P):
    train, held, home = split(E, P)
    x0 = initialize(c, X, obj, E, P, train)
    data = (obj, E[train], P[train])
    sol = least_squares(bundle, x0, jac=lambda x, *a: bundle(x, *a, jac=True),
                        args=data, loss='soft_l1', x_scale='jac', max_nfev=80)
    x = sol.x
    if not sol.success or not np.isfinite(x).all():
        raise ValueError('joint fit failed')
    new = rectify(unpack(x))
    U, B = transform(x[24:30]), transform(x[30:36])
    if not (.11 < np.linalg.norm(new['T']) < .13 and new['T'][0, 0] < -.10):
        raise ValueError('invalid rig geometry')
    for j in ('1', '2'):
        k = new['K'+j]
        if not (np.all(np.abs(k[:2, 2]-[640, 360]) < [320, 180])
                and np.all(np.abs(k.diagonal()[:2]/c['K'+j].diagonal()[:2]-1) < .15)):
            raise ValueError('implausible intrinsic solution')
    initial = E[train[0]]@X@local_board(c, obj, P[train[0]])
    def fixed(y):
        return np.concatenate([(project(c, np.linalg.inv(E[i]@X)@transform(y), obj)
                                - P[i]).ravel() for i in train])
    base = least_squares(fixed, vector(initial), loss='soft_l1', x_scale='jac')
    if not base.success:
        raise ValueError('baseline fit failed')
    report = dict(candidate_only=True, absolute_accuracy_verified=False,
                  ee_T_left_m=U.tolist(), base_T_board_m=B.tolist(),
                  baseline_mm=float(1000*np.linalg.norm(new['T'])),
                  train_indices=train.tolist(), pixel_scale=PIXEL_SCALE, pose_scale_m=POSE_SCALE_M,
                  train_min_uv=P[train].min((0, 2)).tolist(), train_max_uv=P[train].max((0, 2)).tolist())
    for key, params, eye, board in [('original', c, X, transform(base.x)), ('joint', new, U, B)]:
        report[key] = {tag: score(params, eye, board, obj, E, P, ids)
                       for tag, ids in [('held', held), ('home', home)]}
    return new, report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('sessions', type=Path, nargs='+')
    parser.add_argument('--replay-pair', action='store_true', help='offline older two-session diagnostic')
    args = parser.parse_args()
    if len(args.sessions) != (2 if args.replay_pair else 3) or args.output.exists():
        parser.error('use a new output directory and the required number of sessions')
    cv2.setNumThreads(1)
    data = read_sessions(args.sessions)
    new, report = fit(*data)
    report['sessions'] = [r.name for r in args.sessions]
    report['used_views'] = [[f.relative_to(r).as_posix() for f in views(r)] for r in args.sessions]
    report['gauges_mm'] = load(args.sessions[0], 'gauges')
    report['replay_pair'] = args.replay_pair
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output/'joint_stereo.npz', **new)
    report['stereo_sha256'] = hashlib.sha256((args.output/'joint_stereo.npz').read_bytes()).hexdigest()
    report['source_sha256'] = {f: hashlib.sha256((args.sessions[0]/f).read_bytes()).hexdigest()
                               for f in ('stereo_calib.npz', 'T_ee_cam.txt')}
    (args.output/'joint_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    for key in ('original', 'joint'):
        s = report[key]['held']
        print(key, 'held XY RMS/max mm', s['xy_rms_mm'], s['xy_max_mm'],
              'epipolar p95 px', s['vertical']['abs_p95_px'])
    print('Offline candidate only. No station parameters installed.')
