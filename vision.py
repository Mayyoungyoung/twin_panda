"""901 /usr/bin/python3. High survey and offline stereo registration."""
import sys
import subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'runtime/skills'))
import sliding_table_full as station
import sliding_table_full_vision as vision
from sliding_table_session import save_json
from sliding_table_survey import capture, CALIB, view_q
from sliding_table_motion import JointPlan, kinematics

anchors = ROOT/'runtime/anchors'
if (anchors/'READY').is_file():
    origin=vision.ROOT
    for name in ('A','B','C','S','H'):
        setattr(vision,name,anchors/getattr(vision,name).relative_to(origin))
    vision.ROOT=station.ROOT=anchors
    vision.ARCHIVE=station.ARCHIVE={k:anchors/v.relative_to(origin) for k,v in vision.ARCHIVE.items()}
    station.OBSERVE=station.HERE/'read_wrench.so'

VIEWS = ('parts', 'parts2', 'rail', 'rail2', 'handle', 'handle2')
START_TORQUE_LIMIT_NM = 1.8
START_SAMPLES = 250


def survey_path():
    plan = JointPlan(station.HOME)
    for name in (*VIEWS, None):
        plan.joint(view_q(name) if name else station.HOME, .022)
        m = plan.steps[-1]
        for q in np.linspace(*m.points, 201):
            xyz = kinematics(q)[0][:3, 3]
            if not (np.all(xyz > [.26, -.23, .38]) and np.all(xyz < [.53, .28, .50])):
                raise ValueError('survey outside high corridor')
    print('Survey segments and seconds', station.verify(plan, station.load_driver()))
    return plan


def capture_scene(dest, move):
    import shutil
    if move:
        ready()
    plan = survey_path() if move else None
    with station.session(station.HOST, 'survey', dest, video=False) as run:
        station.check_home(run)
        for file in ('output/stereo_calib.npz', 'handeye_result/T_ee_cam.txt'):
            shutil.copy2(CALIB/file, dest)
        capture(run, 'center')
        if move:
            for step, name in zip(plan.steps, (*VIEWS, None)):
                if (dest.parent/'STOP').exists() or run.rec.hand.read_once().is_grasped:
                    raise RuntimeError('survey interrupted')
                station.play(run, step, 'survey')
                _, ee = run.current()
                if not np.allclose(ee[:3, 3], step.target[:3, 3], atol=.002, rtol=0):
                    raise RuntimeError('survey tracking error')
                if name:
                    capture(run, name)
        station.check_home(run)
        save_json(dest/'hand.json', dict(width=run.rec.hand.read_once().width))
    subprocess.run([str(station.FFS), '-Bu', str(station.HERE/'sliding_table_depth.py'), str(dest)], check=True)


def register(dest, home, old=None):
    # Previously saved views are allowed for simulation only.
    base = old/'stop' if old else home
    handle = old/'handle' if old else home
    refs = vision.read(station.REF)
    for d in (base, handle, home):
        for f in ('T_ee_cam.txt', 'stereo_calib.npz'):
            if (d/f).read_bytes() != (vision.ARCHIVE['stop']/f).read_bytes():
                raise ValueError('calibration changed')
    stop = vision.localize('stop', base, refs, dest)
    c = stop['report']['centers_mm']
    parts = {}
    raw = {}
    for tag, names in [('pin1', vision.PAIRS), ('pin2', vision.PAIRS),
                       ('handle', ('handle','handle2'))]:
        data = np.array([vision.observe((handle if tag=='handle' else base)/n, tag, dest) for n in names])
        raw[tag] = data
        diff = data - refs[tag][tag]
        if np.max(abs(diff)) > 12 or np.linalg.norm(diff[0,0,:2]-diff[1,0,:2]) > 2.2:
            raise ValueError(tag+' unreliable relative registration')
        parts[tag] = c[tag] + diff[:,0,:2].mean(0)
    raw['center'] = vision.observe(home/'center', 'carriage', dest)[0]
    if old:
        # HOME and parts have different biases. Only approximate this for offline trials.
        carriage = c['carriage'] + raw['center'][:2] - refs['carriage']['carriage'][0][0][:2]
    else:
        result = vision.localize('carriage', home, refs)
        carriage = result['pickup']
        if np.linalg.norm(raw['center'][:2] - result['observations']['carriage'][0][0][:2]) > 7:
            raise ValueError('carriage views disagree')
        if np.linalg.norm(stop['target']-result['target']) > 2:
            raise ValueError('rail views disagree')
    def angle(key):
        x,y = np.subtract(c[key+'2'],c[key+'1'])
        return np.arctan2(y,x)
    a = angle('rail') + np.pi/2
    # CAD guide holes at (-92, +/-32) mm in guide frame.
    guide = np.array(c['rail']) + 92*np.array([np.cos(a),np.sin(a)])
    poses = dict(guide_base=[*guide,np.degrees(a)], end_stop=[*c['stop'],np.degrees(angle('stop'))-90],
                 carriage=[*carriage,0], handle=[*parts['handle'],0],
                 pin_right=[*parts['pin1'],0], pin_left=[*parts['pin2'],0])
    if not np.isfinite(list(poses.values())).all():
        raise ValueError('nonfinite scene')
    state = vision.read(home/'center/state.json')[0]
    hand = vision.read(home/'hand.json')
    save_json(dest/'scene.json', dict(poses_base_mm_deg=poses, q=state['q'], width=hand['width'],
        live=old is None, raw=raw, home=str(home), supplementary=str(old) if old else None,
        assumptions='CAD heights, upright parts and nominal carriage yaw. Holders concentric with pins.'))
    print(poses)


def check_start(samples,hand):
    if len(samples)!=START_SAMPLES:
        raise RuntimeError('incomplete idle sample window')
    state=samples[-1]
    wrench=np.asarray([row.O_F_ext_hat_K for row in samples])
    if wrench.shape!=(START_SAMPLES,6) or not np.isfinite(wrench).all():
        raise RuntimeError('invalid external wrench')
    peak=float(np.max(np.linalg.norm(wrench[:,3:],axis=1)))
    if peak>=START_TORQUE_LIMIT_NM:
        raise RuntimeError(f'idle torque peak {peak:.4f} N m must be below {START_TORQUE_LIMIT_NM} N m')
    if (any(not str(row.robot_mode).endswith('kIdle') for row in samples) or hand.is_grasped
        or not np.max(np.abs(np.subtract(state.q,station.HOME)))<.003
        or not np.max(np.abs(state.dq))<.04 or not np.max(np.linalg.norm(wrench[:,:3],axis=1))<7):
        raise RuntimeError('expected empty idle HOME and quiet wrench')
    return peak


def ready():
    from panda_py import libfranka
    robot=libfranka.Robot(station.HOST)
    samples=[robot.read_once() for _ in range(START_SAMPLES)]
    return check_start(samples,libfranka.Gripper(station.HOST).read_once())


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--home',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--survey',action='store_true')
    args = p.parse_args()
    station.cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    home = args.home or args.out/'camera'
    if not args.home:
        capture_scene(home, args.survey)
    if args.archive or (home/'parts').exists():
        register(args.out,home,args.archive)
