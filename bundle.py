"""Copy only required private station assets into runtime/. Never publish runtime/."""
from pathlib import Path
from shutil import copy2,copytree,ignore_patterns
from experiment import ROOT, setup

BASE=Path.home()/'sliding_table_runs'
TARGET=ROOT/'runtime/anchors'
VIEWS={
 '20261215_1922_retry/survey':['parts','rail'],
 '20261216_1646_stop/survey':['parts','parts2','rail','rail2'],
 '20261216_1702_pin1/resurvey':['parts','parts2','rail','rail2'],
 '20261216_1728_pin2/survey':['parts','parts2','rail','rail2'],
 '20261216_1753_handle/survey':['handle','handle2','rail','rail2'],
 '20261216_1753_handle/matched':['post1','post2'],
 '20261216_1941_stop/stop':['parts','parts2','rail','rail2'],
 '20261217_1551_full/stop':['hover_0']}


def bundle():
    setup()
    for folder,views in VIEWS.items():
        src=BASE/folder
        target=TARGET/folder
        target.mkdir(parents=True,exist_ok=True)
        for filename in ['stereo_calib.npz','T_ee_cam.txt']:
            copy2(src/filename,target)
        for view in views:
            copytree(src/view,target/view,dirs_exist_ok=True,ignore=ignore_patterns('*.avi','*.mp4'))
    for path in ['20261215_1922_retry/retry_vision.json','20261216_1646_stop/stop_vision.json',
                 '20261216_1702_pin1/trial/commands.json','20261216_1702_pin1/align/progress.json',
                 '20261216_1728_pin2/trial/commands.json','20261216_1728_pin2/trial/progress.json',
                 '20261216_1753_handle/trial/commands.json','20261216_1753_handle/trial/progress.json',
                 '20261217_1551_full/trial_result.json','20261217_1551_full/stop/localization.json',
                 '20261217_1551_full/stop_hold.json','20261217_1551_full/feedback.json']:
        (TARGET/path).parent.mkdir(parents=True,exist_ok=True)
        copy2(BASE/path,TARGET/path)
    (TARGET/'READY').touch()


if __name__=='__main__':
    bundle()
