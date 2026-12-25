"""901 read-only high-hover capture. No trajectory, jaw or camera configuration changes to Kinect."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import mmap
from pathlib import Path
import struct
import time
import cv2
import numpy as np

from near_static import Reader, check_stop, stationary_capture, check_burst, save_json
from station_calibration import hashes, ACTIVE


def frames(folder):
    seq = []
    colors = []
    deadline = time.monotonic() + 9
    with open("/dev/shm/nuitrack_frame", "rb") as f, mmap.mmap(
        f.fileno(), 0, access=mmap.ACCESS_READ
    ) as m:
        if len(m) != 16 + 640 * 480 * 5:
            raise ValueError("unexpected Nuitrack frame format")
        while len(seq) < 120:
            if time.monotonic() > deadline:
                raise ValueError("stale Kinect stream")
            time.sleep(0.007)
            n = struct.unpack_from("I", m)[0]
            if seq and n <= seq[-1][0]:
                continue
            # Read two copies between publications. The producer increments seq after the write.
            time.sleep(0.001)
            stamp = time.monotonic_ns()
            a = m[: 16 + 640 * 480 * 3]
            if n != struct.unpack_from("I", a)[0] or a != m[: len(a)]:
                continue
            us = struct.unpack_from("Q", a, 8)[0]
            if abs(time.time() - us * 1e-6) > 0.25:
                raise ValueError("stale publication")
            seq.append([n, stamp, us])
            colors.append(np.frombuffer(a, np.uint8, offset=16).reshape(480, 640, 3))
    if len({hash(c.tobytes()) for c in colors}) < 60:
        raise ValueError("frozen RGB")
    np.save(folder / "rgb.npy", np.stack(colors))
    save_json(folder / "kinect_times.json", seq)
    return seq


def collect(root, name):
    check_stop(root)
    if hashes(root / "holes", flat=True) != ACTIVE:
        raise ValueError("different wrist calibration")
    r = Reader(root)
    dest = root / name
    if dest.parent != root or not name.startswith("kinect_"):
        raise ValueError("new kinect_ subdirectory required")
    a = r.read_state()
    dest.mkdir()
    r.root = dest
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(frames, dest)
        for i in range(2):
            check_stop(root)
            stationary_capture(r, f"burst{i}", True)
            check_burst(dest / f"burst{i}")
        seq = job.result()
    b = r.read_state()
    if not a["monotonic_ns"] < seq[0][1] < seq[-1][1] < b["monotonic_ns"]:
        raise ValueError("invalid acquisition order")
    save_json(
        dest / "capture.json",
        dict(
            before=a,
            after=b,
            calibration=ACTIVE,
            source="Nuitrack BGR 640x480, asynchronous stationary STYT",
            frames=len(seq),
        ),
    )
    print("Static only", dest, len(seq), a["width"], b["width"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    args = p.parse_args()
    collect(args.root.resolve(), args.name)
