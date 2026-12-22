"""One 901 entry point. With no flags, print help and issue no commands."""
import argparse
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
ENV=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
SIM=Path.home()/'twinsift_repair_20261103/venv/bin/python'
SYS='/usr/bin/python3'


def call(interpreter,script,*args,secret=False):
    env=ENV.copy()
    if not secret:
        env.pop('DEEPSEEK_API_KEY',None)
    subprocess.run([interpreter,'-Bu',ROOT/script,*args],cwd=ROOT,env=env,check=True)


def setup():
    import shutil
    runtime=ROOT/'runtime'
    runtime.mkdir(exist_ok=True)
    for src,name in [('twingraph_sliding_table_20261123/code','twin'),
                     ('sliding_table_runs/20261222_1555_upper_resume/program','skills')]:
        source=Path.home()/src
        if not (runtime/name).exists():
            def skip(folder, names):
                return [n for n in names if n in ('__pycache__','sliding_table_stop_reference.npz',
                            'sliding_table_pin1.npz','sliding_table_full_refs.json') or (Path(folder)/n).is_symlink()]
            shutil.copytree(source,runtime/name,ignore=skip)
    # The old experiments folder links to many GB of training logs.
    # Copy modules and frozen inference artifacts only.
    dest=runtime/'twin/experiments'
    orig=Path.home()/'twingraph_sliding_table_20261123/code/experiments'
    for source in orig.iterdir():
        if not source.is_symlink() or not source.is_dir():
            continue
        target=dest/source.name
        if target.exists() and not target.is_symlink():
            continue
        temp=dest/(source.name+'.staging')
        temp.mkdir(exist_ok=True)
        for path in source.glob('*.py'):
            shutil.copy2(path,temp)
        if source.name.startswith('paper_'):
            for pattern in ('E0/training/hazard_freeze.json','E0/training/duration.json',
                            'E0/training/models/local_survival_*.pt','E3/scorer/freeze.json'):
                for path in source.glob(pattern):
                    out=temp/path.relative_to(source)
                    out.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(path,out)
        if target.is_symlink():
            target.unlink()
        temp.rename(target)
    if not SIM.exists():
        raise FileNotFoundError(SIM)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--test',action='store_true',help='offline tests only')
    mode.add_argument('--static',action='store_true',help='stationary HOME capture only')
    mode.add_argument('--survey',action='store_true',help='moves empty arm, then plans and simulates')
    mode.add_argument('--execute',action='store_true',help='survey motion and supervised assembly')
    p.add_argument('--from-sync',type=Path,help='use an unused live initial snapshot; no new survey')
    p.add_argument('--budget',type=int,default=1800)
    a=p.parse_args()
    if not 1<=a.budget<=3600:
        p.error('budget in seconds, 1..3600')
    if a.from_sync and (a.static or a.test):
        p.error('--from-sync is for --survey or --execute only')
    setup()
    if a.test:
        call(SYS,'test_pipeline.py','-v')
        return
    if a.static:
        root=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        call(SYS,'vision.py',root)
        return
    if a.from_sync:
        from skills import snapshot
        root=a.from_sync.resolve()
        snapshot(root)
        if any((root/n).exists() for n in ('deepseek.json','request.json','robot','STOP')):
            raise RuntimeError('snapshot consumed or stopped')
    else:
        from sync_twin import sync
        root=sync()
    import getpass
    if not ENV.get('DEEPSEEK_API_KEY'):
        ENV['DEEPSEEK_API_KEY']=getpass.getpass('DeepSeek API key: ')
    if not ENV['DEEPSEEK_API_KEY']:
        raise RuntimeError('missing key')
    call(SIM,'planner.py',root,'generate','screen',secret=True)
    ENV.pop('DEEPSEEK_API_KEY',None)
    try:
        call(SIM,'verify.py',root,'--budget',str(a.budget))
        call(SYS,'execute.py',root,*(['--execute'] if a.execute else []))
    finally:
        call(SYS,'report.py',root)


if __name__=='__main__':
    main()
