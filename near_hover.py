"""Right pin inspection only. Uses this run's rim centre. No insertion or release."""
import argparse
from pathlib import Path
import time
import numpy as np
from right_transfer import held_start, preview, upright, analyze
from pin_calibration import (s, JointPlan, check_stop, load, save_json, check_burst,
                             feedback, stationary_capture, pickup, confirm, sha, FILES, CALIB)


def reference(root):
    src=root/'source'
    for folder in [root,root/'holes',src,src/'held',root/'hover']:
        check_stop(folder)
    r=load(root/'posts.json')
    run=load(root/'holes/run.json')
    scan=load(src/'camera/run.json')
    if not (run['status']==scan['status']=='complete' and run['run']=='seated_holes'
            and run['end_monotonic_ns']==r['end_monotonic_ns']<scan['start_monotonic_ns']
            and 0<time.monotonic_ns()-r['end_monotonic_ns']<3600e9
            and r['xy_consistent'] and max(r['max_held_xy_mm'])<.5
            and max(r['repeat_xy_mm'])<.5 and r['edge_p95_px']<4.
            and r['datum_source']=='stereo_locator_tops_and_CAD'
            and abs(r['cad_minus_free_z_mm'])<.5):
        raise ValueError('require fresh near XY observations')
    for file,rel in FILES.items():
        if not sha(root/'holes'/file)==sha(src/'camera'/file)==sha(CALIB/rel)==r['calibration'][file]:
            raise ValueError('different calibration')
    for file,value in r['sha256'].items():
        if sha(root/'holes'/file)!=value:
            raise ValueError('changed survey')
    xy=np.asarray(r['centers_mm'][0][:2])
    if not (xy.shape==(2,) and np.linalg.norm(xy-[532,20])<4):
        raise ValueError('outside inspection area')
    return xy


def high(q,xy):
    p=JointPlan(q)
    t=upright()
    t[:3,3]=np.r_[xy,200.]*.001
    s.overhead(p,t,0,s.SEEDS['pin1'][1])
    p.steps[0].speed=.022
    p.line(s.at_z(t,175),.004)
    checked=preview(p,inspection_xy=t[:2,3])
    return p,checked


def validate(e):
    if not (e['pin']=='pin1' and e['lift_status']=='complete' and
            e['median_tilt_deg']<1.5 and e['axis_spread_deg']<1.
            and e['max_static_deviation_mm']<.25 and len(e['frames'])==6
            and all(f['tilt_deg']<1.5 and max(f['p90_px'])<4. for f in e['frames'])
            and np.linalg.norm(e['median_tip_ee_mm'][:2])<4 and 54<e['median_tip_ee_mm'][2]<70):
        raise ValueError('unreliable right pin grip or tip')


def hover(root,expected,xy):
    src=root/'source'
    lift=src/'held'
    pre=load(lift/'preflight.json')
    scan=load(src/'pin_scan.json')
    if pre['hashes']!=scan['hashes'] or pre['xy']!=scan['xy_mm']:
        raise ValueError('changed pickup')
    evidence=analyze(src)
    print('Single-grip estimate',evidence['median_tip_ee_mm'],evidence['median_tilt_deg'])
    save_json(src/'silhouette_candidate.json',evidence)
    validate(evidence)
    baseline=next(x['width'] for x in load(lift/'feedback.json') if x['held'])
    confirm('Supervised right pin high observation only. No insertion or release.','HOVER')
    if (not np.array_equal(reference(root),xy) or
            not 0<time.monotonic_ns()-load(lift/'run.json')['end_monotonic_ns']<900e9):
        raise ValueError('lift expired or reference changed')
    q=held_start(root,baseline,expected)
    plan,checked=high(q,xy)
    sensor=s.read_sensor()
    folder=root/'hover'
    with s.session(s.HOST,'near_hover',folder,video=False) as run:
        run.feedback=[]
        save_json(folder/'preview.json',dict(**checked,xy_mm=xy))
        def state():
            for d in (root,src,folder):
                check_stop(d)
            obs=feedback(run,sensor,'pin1',True,baseline)
            if np.linalg.norm(obs['delta_mm'])>.7 or s.contact(obs['delta_mm'][2],obs['wrench'][2]):
                raise RuntimeError('transfer tracking/contact')
        for step,name in zip(plan.steps,['z200','z175']):
            state()
            s.play(run,step,'right pin high inspection')
            state()
            (folder/name).mkdir()
            for i in range(2):
                time.sleep(.7)
                state()
                path=f'{name}/burst{i}'
                stationary_capture(run,path,True)
                check_burst(folder/path)
                state()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    root=a.root.resolve()
    xy=reference(root)
    q=pickup('pin1',load(root/'source/pin_scan.json')['xy_mm']).q
    print('High only',xy,high(q,xy)[1])
    if a.execute:
        hover(root,q,xy)
