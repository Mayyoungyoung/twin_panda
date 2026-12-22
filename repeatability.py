"""Compare saved surveys within a run. No motion, FCI access or archived survey images."""
import argparse
from pathlib import Path
import numpy as np
from vision import station, save_json
from sliding_table_vision import View, measure, TARGETS
from sliding_table_disparity import residual, features, estimate


def measure_burst(base, name, tags):
    coords, errors, vertical = [], [], []
    for frame in range(3):
        view=View(base/name,base/name/f'pair{frame}.png')
        xyz, offset, dy = [], [], []
        for tag in tags:
            for point in measure(view,tag):
                if min(point['scores']) < .60:
                    raise ValueError(f'{name} {tag}: weak contours in frame {frame}')
                left,right=point['image_xy']
                xyz.append(point['xyz'])
                offset.append(residual(view,left,right,TARGETS[tag][1]))
                dy.append(left[1]-right[1])
        coords.append(xyz)
        errors.append(offset)
        vertical.append(dy)
    if not all(np.isfinite(x).all() for x in (coords,errors,vertical)):
        raise ValueError('nonfinite stereo observation')
    return np.median(coords,axis=0),np.array(errors),np.array(vertical)


def shared_shift(first, second):
    """Use post medians, independently cross-check with both caps in each view."""
    for fn in ('T_ee_cam.txt','stereo_calib.npz'):
        if (first/fn).read_bytes()!=(second/fn).read_bytes():
            raise ValueError('calibration changed')
    posts,_,stable=features(first)
    current,_,valid=features(second)
    def caps(folder):
        return np.array([np.median(measure_burst(folder,n,('pin1','pin2'))[1],axis=0)
                         for n in ('parts','parts2')])
    delta=current-posts
    pins=caps(second)-caps(first)
    mask=stable & valid
    shift=estimate(delta,pins,mask)
    return dict(posts_px=delta,pins_px=pins,stable=mask,shift_px=shift,
                max_pin_residual_px=float(abs(pins[:,:,0]-shift).max()))


def compare(first, second):
    for fn in ('T_ee_cam.txt','stereo_calib.npz'):
        if (first/fn).read_bytes()!=(second/fn).read_bytes():
            raise ValueError('calibration changed')
    a,b,ma=features(first)
    c,d,mc=features(second)
    mask=ma & mc
    if min(mask.sum(axis=1))<3:
        raise ValueError('insufficient stable posts')
    shift=float(np.median((c-a)[:,:,0][mask]))
    observations={}
    pin_deltas=[]
    for name in ('parts','parts2','rail','rail2'):
        tags=('pin1','pin2','stop') if name.startswith('parts') else ('rail',)
        x,u,v=measure_burst(first,name,tags)
        y,w,z=measure_burst(second,name,tags)
        if name.startswith('parts'):
            pin_deltas.extend((np.median(w,axis=0)-np.median(u,axis=0))[:2,0])
        observations[name]=dict(
            features=['pin1','pin2','stop1','stop2'] if name.startswith('parts') else ['rail1','rail2'],
            delta_xyz_mm=y-x,delta_xy_norm_mm=np.linalg.norm((y-x)[:,:2],axis=1),
            max_abs_vertical_error_px=np.max(np.abs([v,z])),
            within_burst_range_px=np.ptp([u,w],axis=1)[:,:,0],
            hole_spacing_mm=[np.linalg.norm(p[-1,:2]-p[-2,:2]) for p in (x,y)])
    return dict(first=first.name,second=second.name,stable_posts=mask,
        post_shift_px=shift,max_pin_residual_single_px=np.max(abs((d-b)[:,:,0]-shift)),
        max_pin_residual_median_px=np.max(abs(np.array(pin_deltas)-shift)),
        max_xy_mm=max(np.max(row['delta_xy_norm_mm']) for row in observations.values()),
        max_abs_z_mm=max(np.max(abs(row['delta_xyz_mm'][:,2])) for row in observations.values()),
        views=observations)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    station.cv2.setNumThreads(1)
    result=compare(args.root/'camera',args.root/'robot/stop')
    dest=args.root/'repeatability.json'
    save_json(dest,result)
    print(dest.read_text())
