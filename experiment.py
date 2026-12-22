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
        if not (runtime/name).exists():
            shutil.copytree(Path.home()/src,runtime/name,ignore=shutil.ignore_patterns('__pycache__'))
    if not SIM.exists():
        raise FileNotFoundError(SIM)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--test',action='store_true',help='offline tests only')
    mode.add_argument('--static',action='store_true',help='stationary HOME capture only')
    mode.add_argument('--survey',action='store_true',help='moves empty arm, then plans and simulates')
    mode.add_argument('--execute',action='store_true',help='survey motion and supervised assembly')
    p.add_argument('--budget',type=int,default=1800)
    a=p.parse_args()
    if not 1<=a.budget<=3600:
        p.error('budget in seconds, 1..3600')
    setup()
    if a.test:
        call(SYS,'test_pipeline.py','-v')
        return
    root=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    print('Run directory',root,flush=True)
    if a.static:
        call(SYS,'vision.py',root)
        return
    import fcntl
    import getpass
    if not ENV.get('DEEPSEEK_API_KEY'):
        ENV['DEEPSEEK_API_KEY']=getpass.getpass('DeepSeek API key: ')
    if not ENV['DEEPSEEK_API_KEY']:
        raise RuntimeError('missing key')
    with (Path.home()/'.twingraph_panda_sliding_table.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        call(SYS,'vision.py',root,'--survey')
    call(SIM,'planner.py',root,'build','generate','screen',secret=True)
    ENV.pop('DEEPSEEK_API_KEY',None)
    try:
        call(SIM,'verify.py',root,'--budget',str(a.budget))
        call(SYS,'execute.py',root,*(['--execute'] if a.execute else []))
    finally:
        call(SYS,'report.py',root)


if __name__=='__main__':
    main()
