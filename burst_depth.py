"""只对落盘的双目图调用 901 本地 Fast FoundationStereo，不连接机器人。"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from station_calibration import configure_ffs, snapshot


def compute(directory,scale=1.):
    if not 0.25<=scale<=1.:
        raise ValueError('invalid inference scale')
    profile=snapshot(directory)
    root = Path.home()/"Fast-FoundationStereo-master"
    sys.path.insert(0, str(root))
    from scripts import test as ffs
    configure_ffs(ffs,directory/"stereo_calib.npz")
    print(profile,'rectified fx',ffs.FX_RECT_ORI,'baseline m',ffs.BASELINE,flush=True)
    model = ffs.load_model(str(root/"weights/23-36-37/model_best_bp2_serialize.pth"), 8, 384)
    for view in sorted(p.parent for p in directory.glob("*/pair1.png")):
        values=[]
        for i in range(3):
            pair=view/f"pair{i}.png"
            left,right=ffs.rectify_pair(*ffs.read_side_by_side(str(pair)))
            if scale!=1.:
                left,right=[cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                            for im in (left,right)]
            disp=ffs.infer_disparity(model,left,right,valid_iters=8)
            if scale!=1.:
                disp=cv2.resize(disp,(1280,720),interpolation=cv2.INTER_LINEAR)*(1280./disp.shape[1])
            values.append(ffs.disparity_to_depth(disp,ffs.FX_RECT_ORI,ffs.BASELINE,remove_invisible=True))
        depth=np.median(values,axis=0)
        if not np.isfinite(depth).any():
            raise ValueError("invalid depth")
        np.save(view/"depth_m.npy",depth)
        print(view.name,"3-frame median depth m",float(np.nanmedian(depth)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scale",type=float,default=1.,help="inference scale after rectification")
    args=parser.parse_args()
    compute(args.directory,args.scale)
