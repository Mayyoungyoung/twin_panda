"""只对落盘的双目图调用 901 本地 Fast FoundationStereo，不连接机器人。"""
import argparse
from pathlib import Path
import sys

import numpy as np


def compute(directory):
    root = Path.home()/"Fast-FoundationStereo-master"
    sys.path.insert(0, str(root))
    from scripts import test as ffs
    with np.load(directory/"stereo_calib.npz") as calib:
        for key in ("K1","D1","K2","D2","R1","R2","P1","P2"):
            if not np.allclose(calib[key].reshape(-1), getattr(ffs, key).reshape(-1), atol=1e-6):
                raise ValueError("FFS 与当前双目标定不匹配 " + key)
    model = ffs.load_model(str(root/"weights/23-36-37/model_best_bp2_serialize.pth"), 8, 384)
    for view in sorted(p.parent for p in directory.glob("*/pair1.png")):
        values=[]
        for i in range(3):
            pair=view/f"pair{i}.png"
            left,right=ffs.rectify_pair(*ffs.read_side_by_side(str(pair)))
            disp=ffs.infer_disparity(model,left,right,valid_iters=8)
            values.append(ffs.disparity_to_depth(disp,ffs.FX_RECT_ORI,ffs.BASELINE,remove_invisible=True))
        depth=np.median(values,axis=0)
        if not np.isfinite(depth).any():
            raise ValueError("invalid depth")
        np.save(view/"depth_m.npy",depth)
        print(view.name,"3-frame median depth m",float(np.nanmedian(depth)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compute(parser.parse_args().directory)
