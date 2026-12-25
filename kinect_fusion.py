"""901 fixed-scene Kinect RGB and wrist registration. Offline diagnostics only."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from handeye_fit import corners, grid
from near_fit import load, read_view, setup, fixed_height, digest
from cad_aperture import centers
from station_calibration import ACTIVE, hashes
from pin_silhouette import surface, hull
from hover_report import edge_samples


def unproject(pts, cam, ee, B):
    r, t, K, D = cam
    R = cv2.Rodrigues(r)[0]
    C = ee[:3, 3] * 1000 - ee[:3, :3] @ R.T @ t
    n = B[:3, 2]
    v = cv2.undistortPoints(np.array(pts, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    d = np.c_[v, np.ones(len(v))] @ R @ ee[:3, :3].T
    points = C + d * ((B[:3, 3] * 1000 - C) @ n / (d @ n))[:, None]
    return (points - B[:3, 3] * 1000) @ B[:3, :3]


def paper(eyes, cams, ee, B):
    # Paper is white against a wood edge. Fit long edge and right corner
    # on the former board plane. No assumption of a fixed in-plane pose.
    lines = []
    for eye, cam in enumerate(cams):
        blue = eyes[eye][:, :, 0].astype(float)
        xx = np.arange(475, 1130) if eye == 0 else np.arange(110, 786)
        rows = blue[:126, xx]
        y = np.argmax(rows[:-3] - rows[3:], axis=0)
        ii = np.arange(len(y))
        good = (rows[y, ii] > 145) & (rows[y, ii] - rows[y + 3, ii] > 45) & (y > 2) & (y < 112)
        if good.sum() < 400:
            raise ValueError("missing long paper edge")
        pts = unproject(np.c_[xx[good], y[good] + 1.5], cam, ee, B)[:, :2]
        lines.append(pts)
    pts = np.vstack(lines)
    slopes = [np.polyfit(q[:, 0], q[:, 1], 1)[0] for q in lines]
    if abs(slopes[0] - slopes[1]) > 0.015:
        raise ValueError("paper views disagree")
    line = least_squares(
        lambda v: pts[:, 1] - pts[:, 0] * v[0] - v[1], [0.0, -105.0], loss="soft_l1", f_scale=0.25
    )
    theta = np.arctan(line.x[0])
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    yy = np.arange(4, 77)
    blue = eyes[1][:, :, 0].astype(float)
    cols = blue[yy, 780:881]
    x = np.argmax(cols[:, :-3] - cols[:, 3:], axis=1)
    ii = np.arange(len(x))
    good = (cols[ii, x] > 150) & (cols[ii, x] - cols[ii, x + 3] > 35) & (x > 0) & (x < 96)
    if good.sum() < 45:
        raise ValueError("missing paper corner")
    side = unproject(np.c_[x[good] + 781.5, yy[good]], cams[1], ee, B)[:, :2]
    a = (side @ R)[:, 0]
    b = (pts @ R)[:, 1]
    # Printed corner with respect to grid origin in the joint calibration view.
    shift = R @ (np.array([np.median(a), np.median(b)]) - [-147.75, -105.0])
    if (
        max(np.percentile(abs(q - np.median(q)), 95) for q in (a, b)) > 1.0
        or abs(theta) > 0.08
        or np.linalg.norm(shift) > 15
    ):
        raise ValueError("paper fit out of range")
    Q = np.eye(4)
    Q[:2, :2] = R
    Q[:2, 3] = shift * 0.001
    return B @ Q, dict(
        angle_deg=np.degrees(theta),
        shift_on_old_plane_mm=shift.tolist(),
        edge_slopes=slopes,
        edge_p95_mm=np.percentile(abs(line.fun), 95),
    )


def holes(g, threshold):
    a = g[360:415, 308:378]
    count, labels, stats, centers = cv2.connectedComponentsWithStats((a < threshold).astype("uint8"))
    found = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if (
            4 <= w <= 10
            and 4 <= h <= 10
            and 14 <= area <= 60
            and x > 0
            and y > 0
            and x + w < 70
            and y + h < 55
        ):
            found.append([*(centers[i] + [308, 360]), w, h, area])
    if len(found) != 2:
        return None
    found = sorted(found)
    dist = np.linalg.norm(np.subtract(found[0][:2], found[1][:2]))
    if 40 < dist < 53:
        return [*found[0], *found[1], dist]


def shaft(g, t):
    roi = g[245:282, 323:346]
    count, labels, stats, centers = cv2.connectedComponentsWithStats((roi < t).astype("uint8"))
    out = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if y != 0 or not (24 < h < 35 and 5 <= w <= 13 and 90 < area < 240):
            continue
        yy, xx = np.where(labels == i)
        rows = np.arange(4, h - 1)
        mids = np.array([np.mean(xx[yy == r]) for r in rows])
        widths = np.array([len(xx[yy == r]) for r in rows])
        m, a = np.polyfit(rows, mids, 1)
        if np.median(widths) < 3 or np.median(widths) > 8 or np.std(mids - a - m * rows) > 0.7:
            continue
        out.append(
            [m * (h - 0.5) + a + 323, h - 0.5 + 245, np.median(widths), h, np.std(mids - a - m * rows)]
        )
    if len(out) == 1:
        return out[0]


def local_cut(roi, weight):
    lo, hi = np.percentile(roi, [5, 80])
    if hi - lo < 20:
        raise ValueError("insufficient local contrast")
    return lo + (hi - lo) * weight


def detect(rgb):
    # ROIs for this fixed 901 view only. Reject a changed scene.
    if rgb.shape != (120, 480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("unexpected RGB burst")
    gs = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in rgb]
    boards = []
    for group in np.array_split(gs, 6):
        boards.append(corners(np.median(group, axis=0).astype("uint8")))
    uv = np.median(boards, axis=0)
    drift = float(np.max(np.linalg.norm(boards - uv, axis=2)))
    if drift > 1.0:
        raise ValueError("board drift")
    rows = []
    for g in gs:
        try:
            h = holes(g, local_cut(np.hstack([g[367:379, 318:330], g[395:407, 355:367]]), 0.6))
            tip = shaft(g, local_cut(g[249:274, 326:343], 0.5))
        except ValueError:
            continue
        if h is None or tip is None:
            continue
        rows.append([*h, *tip])
    if len(rows) < 108:
        raise ValueError("insufficient Kinect visibility")
    p = np.median(rows, axis=0)
    hole_uv = np.array([p[:2], p[5:7]])
    tip_uv = p[11:13]
    if np.max(np.ptp(np.asarray(rows)[:, [0, 1, 5, 6, 11, 12]], axis=0)) > 2:
        raise ValueError("unstable RGB observations")
    g = np.median(gs, axis=0)
    cap = g[181:193, 236:252]
    lo, hi = np.percentile(cap, [40, 95])
    if hi - lo < 25:
        raise ValueError("missing reference cap contrast")
    y, x = np.nonzero(cap > (lo + hi) * 0.5)
    if not 14 <= len(x) <= 55:
        raise ValueError("reference pin cap missing")
    other = np.array([x.mean() + 236, y.mean() + 181])
    return (
        uv,
        hole_uv,
        tip_uv,
        other,
        dict(
            valid=len(rows),
            board_max_drift_px=drift,
            hole_uv=hole_uv,
            tip_lower_edge_uv=tip_uv,
            other_cap_uv=other,
            pitch_px=p[10],
            shaft_px=p[13],
        ),
    )


def intr(x):
    fx, fy, cx, cy = x[:4]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def proj(p, x):
    return cv2.projectPoints(np.ascontiguousarray(p, dtype=float), x[4:7], x[7:10], intr(x), None)[
        0
    ].reshape(-1, 2)


def extrinsic(x):
    out = np.eye(4)
    out[:3, :3] = cv2.Rodrigues(x[4:7])[0]
    out[:3, 3] = x[7:10] * 0.001
    return out


def calibrate(obj, uv, ratio=4 / 3, principal=(319.5, 239.5), aux=None):
    # One plane cannot determine all four intrinsics. Assume full 1920x1080
    # resized to 640x480 and zero lens distortion. Probe alternatives below.
    k = np.array([365.0, 480.0, *principal])
    ok, r, t = cv2.solvePnP(obj, uv, intr(k), None)
    if not ok:
        raise ValueError("PnP failed")

    def error(x):
        f = [(proj(obj, x) - uv).ravel() / 0.25, (x[2:4] - principal) / 6.0]
        if ratio is not None:
            f.append([(x[1] - x[0] * ratio) / 0.1])
        if aux is not None:
            point, pixel = aux
            f.append((proj([point], x)[0] - pixel) / 0.7)
        return np.concatenate(f)

    res = least_squares(error, np.r_[k, r.ravel(), t.ravel()], x_scale="jac", max_nfev=300)
    x = res.x
    T = extrinsic(x)
    if not (
        res.success
        and np.isfinite(x).all()
        and np.all((x[:2] > 200) & (x[:2] < 900))
        and np.all(obj @ T[2, :3] + x[9] > 0)
        and np.linalg.inv(T)[2, 3] > 0
    ):
        raise ValueError("invalid camera pose")
    return x


def camera_report(obj, uv, targets, hole_uv, other, other_uv, probe):
    models = {}
    for name, opts in [
        ("resize", {}),
        ("cx_minus", dict(principal=(313.5, 239.5))),
        ("cx_plus", dict(principal=(325.5, 239.5))),
        ("free_ratio", dict(ratio=None)),
        ("auxiliary_cap", dict(ratio=None, aux=(other, other_uv))),
    ]:
        x = calibrate(obj, uv, **opts)
        models[name] = dict(
            K=intr(x),
            base_T_rgb_m=np.linalg.inv(extrinsic(x)),
            grid_rms_px=np.sqrt(np.mean(np.sum((proj(obj, x) - uv) ** 2, axis=1))),
            hole_error_px=np.linalg.norm(proj(targets, x) - hole_uv, axis=1),
            other_cap_error_px=np.linalg.norm(proj([other], x)[0] - other_uv),
            probe_uv=proj([probe], x)[0],
        )
    return models


def silhouette(edges, cams, seed):
    # Independent raw intensity gradients. Keep diagnostics even for a failed
    # contour screen. Do not alter the motion pipeline's silhouette validator.
    def error(v):
        points = surface(v)
        return np.array(
            [
                cv2.pointPolygonTest(poly, tuple(pt), True)
                for pts, cam in zip(edges, cams)
                for poly in [hull(points, cam)]
                for pt in pts
            ]
        )

    def jac(v):
        return np.column_stack([(error(v + d) - error(v - d)) / 0.02 for d in np.eye(5) * 0.01])

    sol = least_squares(
        error,
        seed,
        jac=jac,
        loss="soft_l1",
        f_scale=2.0,
        bounds=([-12, -12, 50, -10, -10], [12, 12, 77, 10, 10]),
        max_nfev=70,
    )
    if not sol.success or sol.active_mask.any() or not np.isfinite(sol.x).all():
        raise ValueError("raw stereo outline could not be fitted")
    p90 = np.array([np.percentile(abs(e), 90) for e in np.split(sol.fun, [len(edges[0])])])
    condition = np.linalg.cond(sol.jac)
    return sol.x, dict(
        p90_px=p90, condition=condition, screen_pass=bool(max(p90) < 4.0 and condition < 120.0)
    )


def wrist(root, folder, B):
    plate = load(root / "posts.json")
    if plate["calibration"] != ACTIVE or hashes(root / "holes", flat=True) != ACTIVE:
        raise ValueError("wrist calibration mismatch")
    cams = setup(root / "holes")
    capture = load(folder / "capture.json")
    rgb_t = np.array(load(folder / "kinect_times.json"))
    if not (
        capture["calibration"] == ACTIVE
        and rgb_t.shape == (120, 3)
        and np.all(np.diff(rgb_t, axis=0) > 0)
    ):
        raise ValueError("unexpected RGB sequence")
    ref = np.asarray(capture["before"]["O_T_EE"])
    old = load(root / "source/silhouette_candidate.json")
    if old["pin"] != "pin1" or old["lift_status"] != "complete":
        raise ValueError("wrong lift")
    axis = np.median([a["shaft_to_tip_unit"] for a in old["frames"]], axis=0)
    seed = np.r_[old["median_tip_ee_mm"], axis[:2] / axis[2] * 40]
    prior = np.array(plate["centers_mm"])
    z = prior[0, 2]
    start = np.r_[prior[0], np.deg2rad(plate["yaw_deg"])]
    obs, frames, boards, states = [], [], [], [capture["before"], capture["after"]]
    last = rgb_t[0, 1]
    for i in range(2):
        path = folder / f"burst{i}"
        a, b = load(path / "state.json")
        states.extend([a, b])
        times = load(path / "times.json")
        if not (
            len(times) == 3
            and last
            < a["monotonic_ns"]
            <= times[0]
            < times[1]
            < times[2]
            <= b["monotonic_ns"]
            < rgb_t[-1, 1]
        ):
            raise ValueError("wrist burst outside RGB interval")
        last = b["monotonic_ns"]
        item, pitch = read_view(path, cams)
        obs.append(item)
        ee = item[0]
        for k in range(3):
            pair = cv2.imread(str(path / f"pair{k}.png"))
            eyes = np.hsplit(pair, 2)
            board, paper_fit = paper(eyes, cams, ee, B)
            boards.append(board)
            # Source estimate initializes the search region only.
            edges = [edge_samples(im.mean(2), seed, cam) for im, cam in zip(eyes, cams)]
            v, report = silhouette(edges, cams, seed)
            direction = np.r_[v[3:] / 40.0, 1.0]
            direction = ee[:3, :3] @ direction / np.linalg.norm(direction)
            tip = ee[:3, :3] @ v[:3] + ee[:3, 3] * 1000
            frames.append(
                dict(
                    burst=i,
                    frame=k,
                    pitch_mm=pitch,
                    tip_base_mm=tip,
                    axis=direction,
                    paper=paper_fit,
                    **report,
                )
            )
    if not (
        states[0]["monotonic_ns"] < rgb_t[0, 1] < rgb_t[-1, 1] < states[1]["monotonic_ns"]
        and all(
            a["held"]
            and abs(a["width"] - states[0]["width"]) < 0.0003
            and np.max(np.abs(a["dq"])) < 0.04
            and np.max(abs(np.array(a["O_T_EE"]) - ref)) < 0.0005
            for a in states
        )
    ):
        raise ValueError("changed pose or grip")
    pose, p95 = fixed_height(obs, cams, start, z)
    targets = centers(pose)
    if p95 >= 4 or np.max(np.linalg.norm(targets - prior, axis=1)) >= 0.5:
        raise ValueError("hole and reference disagree")
    tips = np.array([row["tip_base_mm"] for row in frames])
    tip = np.median(tips, axis=0)
    axes = np.array([row["axis"] for row in frames])
    axis = np.median(axes, axis=0)
    axis /= np.linalg.norm(axis)
    Bfit = boards[np.argmin([np.linalg.norm(b - np.median(boards, axis=0)) for b in boards])]
    return (
        Bfit,
        targets,
        tip,
        axis,
        dict(
            frames=frames,
            hole_centers_mm=targets,
            edge_p95_px=p95,
            tip_median_mm=tip,
            tip_range_mm=np.ptp(tips, axis=0),
            axis=axis,
            tip_minus_hole_mm=tip - targets[0],
            tilt_deg=np.rad2deg(np.arccos(-axis[2])),
            contour_passes=sum(r["screen_pass"] for r in frames),
            cad_height_consistent=plate["z_consistent"],
            candidate_only=True,
        ),
    )


def lateral(x, hole, tip, h_uv, t_uv):
    # The external depth is unregistered. Project onto the image normal to
    # the base-Z line, suppressing sensitivity to the tip's lower rim height.
    foot = proj([hole], x)[0]
    up = proj([hole + [0, 0, 100]], x)[0] - foot
    n = np.array([-up[1], up[0]]) / np.linalg.norm(up)

    def value(delta):
        return n @ (proj([np.r_[hole[:2] + delta, tip[2]]], x)[0] - foot)

    grad = np.array([(value(a) - value(-a)) / 2 for a in np.eye(2)])
    scale = np.linalg.norm(grad)
    if not 0.2 < scale < 2:
        raise ValueError("degenerate external scale")
    return dict(
        normal_base_xy=grad / scale,
        scale_px_per_mm=scale,
        observed_mm=n @ (t_uv - h_uv) / scale,
        stereo_mm=value(tip[:2] - hole[:2]) / scale,
    )


def combine(delta, external, kinect_scale_mm, wrist_scale_mm):
    # Sensitivity study only. Weights are engineering scales, not variances.
    n = external["normal_base_xy"]
    w = wrist_scale_mm**2 / (wrist_scale_mm**2 + kinect_scale_mm**2)
    return delta + n * w * (external["observed_mm"] - external["stereo_mm"])


def evaluate(folder, candidate, frozen=None):
    root = folder.parent
    j = load(candidate / "joint_report.json")
    if (
        j["stereo_sha256"] != ACTIVE["stereo_calib.npz"]
        or digest(candidate / "joint_stereo.npz") != j["stereo_sha256"]
        or not np.array_equal(j["ee_T_left_m"], np.loadtxt(root / "holes/T_ee_cam.txt"))
        or list(j["gauges_mm"]) != [100.0, 100.0]
    ):
        raise ValueError("joint calibration mismatch")
    B = np.asarray(j["base_T_board_m"])
    Bc, targets, tip, axis, wr = wrist(root, folder, B)
    uv, h, t, o, vis = detect(np.load(folder / "rgb.npy", mmap_mode="r", allow_pickle=False))
    scan = load(root / "source/pin_scan.json")
    other = np.r_[
        scan["xy_mm"]["pin2"],
        np.median([a[4] for r in scan["views"].values() for a in r["bursts"]["pin2"]]),
    ]
    obj = 1000 * (grid() @ Bc[:3, :3].T + Bc[:3, 3])
    models = camera_report(obj, uv, targets, h, other, o, tip)
    previous = 1000 * (grid() @ B[:3, :3].T + B[:3, 3])
    old_error = np.linalg.norm(proj(targets, calibrate(previous, uv)) - h, axis=1)
    ext = lateral(calibrate(obj, uv), targets[0], tip, h[0], t)
    model = models["resize"]
    check = None
    if frozen is not None:
        if not (frozen.parent == folder.parent and frozen != folder):
            raise ValueError("use distinct captures in same stationary session")
        old = load(frozen / "kinect_diagnostic.json")
        if (
            old.get("holdout") is not None
            or load(frozen / "capture.json")["after"]["monotonic_ns"]
            >= load(folder / "capture.json")["before"]["monotonic_ns"]
        ):
            raise ValueError("reference must precede holdout")
        model = old["models"]["resize"]
        K = np.asarray(model["K"])
        T = np.linalg.inv(model["base_T_rgb_m"])
        x = np.r_[
            K[0, 0], K[1, 1], K[0, 2], K[1, 2], cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3] * 1000
        ]
        ext = lateral(x, targets[0], tip, h[0], t)
        prev = np.asarray(old["base_T_board_candidate_m"])
        fixed = 1000 * (grid() @ prev[:3, :3].T + prev[:3, 3])
        check = dict(
            frozen_reference=frozen.name,
            grid_rms_px=np.mean(np.sum((proj(fixed, x) - uv) ** 2, axis=1)) ** 0.5,
            hole_errors_px=np.linalg.norm(proj(targets, x) - h, axis=1),
            cap_error_px=np.linalg.norm(proj([other], x)[0] - o),
            frozen_rgb_pose=True,
        )
    # The elevated cap is an independent check of the primary camera fit,
    # under the explicit assumption that pin2 is still in its scanned seat.
    err = max(1.0, max(model["hole_error_px"]), model["other_cap_error_px"])
    kscale = err / ext["scale_px_per_mm"]
    delta = wr["tip_minus_hole_mm"][:2]
    estimates = [combine(delta, ext, kscale, w) for w in (0.5, 1.0, 2.0)]
    fused = estimates[1]
    return dict(
        session=folder.name,
        holdout=check,
        diagnostic_only=True,
        insertion_authorized=False,
        absolute_accuracy_verified=False,
        observations=vis,
        base_T_board_candidate_m=Bc,
        raw_board_hole_errors_px=old_error,
        models=models,
        reference_pin2_mm=other,
        wrist=wr,
        external_lateral=ext,
        external_scale_mm=kscale,
        fused_tip_minus_right_hole_mm=np.r_[fused, tip[2] - targets[0, 2]],
        fused_xy_norm_mm=np.linalg.norm(fused),
        xy_for_wrist_scales_0p5_1_2_mm=estimates,
        assumptions=[
            "RGB resize model, zero distortion, principal point prior",
            "same support plane and print alignment, current paper edges",
            "CAD height candidate and static pin2 reference from this run",
            "one external transverse constraint, unknown systematic errors",
        ],
        primary_model="resize",
        active_profile_changed=False,
    )


def encode(v):
    if isinstance(v, (np.generic, np.ndarray)):
        return v.tolist()
    raise TypeError(type(v).__name__)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--frozen", type=Path, help="earlier capture with base_T_rgb_m for holdout")
    args = p.parse_args()
    result = evaluate(args.folder, args.candidate, args.frozen)
    data = json.dumps(result, default=encode, indent=2, allow_nan=False)
    (args.folder / "kinect_diagnostic.json").write_text(data, encoding="utf8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("wrist", "models", "assumptions")},
            default=encode,
            allow_nan=False,
        )
    )
    print("primary", json.dumps(result["models"]["resize"], default=encode))
    print("wrist", result["wrist"]["contour_passes"], result["wrist"]["tip_minus_hole_mm"])
