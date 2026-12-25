"""Diagnostic only. Compare depth on solid shoulders beside each square opening."""
from pathlib import Path
import argparse
import json
import numpy as np
from station_calibration import snapshot, hashes
from cad_aperture import digest, VIEWS
from vision import station
from sliding_table_vision import View


def assess(root):
    comparison = json.loads((root/'comparison.json').read_text())
    output = {}
    for key, profile in [('original','original'), ('joint','styt_20261225')]:
        folder = root/('ffs_'+key)
        if snapshot(folder) != profile:
            raise ValueError('wrong FFS pair')
        views = []
        for name, row in zip(VIEWS,comparison[key]['views']):
            if row['view'] != name:
                raise ValueError('view order')
            f = folder/name
            for file in ('state.json','times.json','pair0.png','pair1.png','pair2.png'):
                if digest(f/file) != digest(root/'holes'/name/file):
                    raise ValueError('not the same exposure')
            v = View(f, f/'pair1.png')
            if v.depth is None or v.depth.shape != (720,1280):
                raise ValueError('missing FFS depth')
            centers = np.asarray(row['fitted_centers_mm'])
            u = (centers[1]-centers[0])/64.
            normal = np.array([-u[1],u[0],0.])
            medians = []
            for xyz in centers:
                # Two solid strips beside each hole. The center pixel sees the cavity.
                uv = np.array([v.project(xyz+i*u+j*normal,0)[0] for i in np.arange(-3,3.1,.5)
                               for j in [-8,-7,-6,6,7,8]])
                ix = np.unique(np.rint(uv).astype(int),axis=0)
                if not np.all((ix>=0)&(ix<[1280,720])):
                    raise ValueError('surface outside view')
                depth = v.depth[ix[:,1],ix[:,0]]
                valid = np.isfinite(depth)&(depth>0)
                if valid.mean()<.8:
                    raise ValueError('insufficient valid depth')
                z = [v.point(p,d)[2] for p,d in zip(ix[valid],depth[valid])]
                medians.append(float(np.median(z)))
            views.append(dict(view=name, shoulder_z_base_mm=medians))
        if len(views)!=len(VIEWS):
            raise ValueError('incomplete views')
        heights = [v['shoulder_z_base_mm'] for v in views]
        output[key] = dict(calibration=hashes(folder,flat=True), views=views,
                           span_mm=np.ptp(heights,axis=0).tolist())
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    print(json.dumps(assess(parser.parse_args().root), indent=2, allow_nan=False))
