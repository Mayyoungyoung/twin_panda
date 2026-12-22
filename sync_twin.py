"""Initial survey and portable twin export. No assembly or LLM requests."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import csv
from experiment import ROOT, SYS, SIM, ENV, setup, call
from skills import load,digest


def sync(replay=None):
    import fcntl
    root=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    print('Run directory',root,flush=True)
    if replay:
        call(SYS,'vision.py',root,'--replay',Path(replay).resolve())
    else:
        with (Path.home()/'.twingraph_panda_sliding_table.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            call(SYS,'vision.py',root,'--survey')
    return build_snapshot(root,replay is None)


def build_snapshot(root,live):
    from precision import evaluate
    ENV.setdefault('MUJOCO_GL','egl')
    comparison=evaluate(root)
    call(SIM,'planner.py',root,'build')
    call(SIM,'preview.py',root)
    scene=load(root/'scene.json')
    acceptance=load(root/'geometry/layout_acceptance.json')
    if (not acceptance['passed'] or load(root/'layout.json')['scene_digest']!=digest(scene)
        or scene['live']!=live):
        raise ValueError('twin verification failed')
    manifest=dict(schema='twin_panda.sync.v2',live=scene['live'],camera_policy='initial_only',
                  scene_digest=digest(scene),layout_digest=digest(load(root/'layout.json')),
                  acceptance_digest=digest(acceptance),parts=load(root/'placement.json')['coordinates'])
    manifest['consistency']=comparison
    manifest['constraints']=scene['assumptions']
    with (root/'poses.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['part','base_x_mm','base_y_mm','base_z_mm_cad','yaw_deg','source'])
        for key,p in manifest['parts'].items():
            source={'guide_base':'2 holes + 4 posts','end_stop':'2 holes',
                    'carriage':'post + shoulder','handle':'ring, symmetric yaw',
                    'wipe_tool':'top rectangle'}.get(key,'concentric with pin' if
                        key.endswith('holder') else 'cap, symmetric yaw')
            writer.writerow([key,*[round(x*1000,3) for x in p['base_xyz_m']],
                             round(p['yaw_base_deg'],3),source])
    tmp=root/'sync.tmp'
    tmp.write_text(json.dumps(manifest,indent=2,allow_nan=False))
    tmp.replace(root/'sync.json')
    from sync_report import render
    render(root)
    print('Snapshot',root/'sync.json',flush=True)
    print('Portable scene',root/'digital_twin/scene.xml',flush=True)
    return root


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--capture',action='store_true',help='move empty arm through three passes and return HOME')
    m.add_argument('--plan',action='store_true',help='offline survey trajectory preflight')
    m.add_argument('--replay',type=Path,help='offline diagnostic from RUN/camera, never executable')
    args=p.parse_args()
    setup()
    if args.plan:
        from vision import survey_path,schedule
        survey_path()
        print('Stationary stereo bursts',len(schedule()),'pairs',len(schedule())*3)
        return
    sync(args.replay)


if __name__=='__main__':
    main()
