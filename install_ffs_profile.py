"""Bind the commissioned 901 Fast-FoundationStereo entry to TwinPanda. No robot access."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from station_calibration import active

SCRIPT = Path.home()/'Fast-FoundationStereo-master/scripts/test.py'
ORIGINAL = '871c2d84d1ece276f89faa744206d03efdbd7dda02446cce94801488503729ea'
BACKUP = SCRIPT.with_name('test.py.pre_joint_20261225')


def patched(data):
    if hashlib.sha256(data).hexdigest() != ORIGINAL:
        raise ValueError('unexpected FFS entry, refusing to overwrite local edits')
    start = data.index(b'CALIB_W = 1280')
    finish = data.index(b'\n', data.index(b'BASELINE = abs(', start))
    loader = Path(__file__).resolve().with_name('station_calibration.py')
    code = ("# TwinPanda STYT pair, before rectification or loading the network.\n"
            "import runpy as _runpy\n"
            f"_runpy.run_path({str(loader)!r})['configure_live_ffs'](sys.modules[__name__])\n")
    result = data[:start] + code.encode() + data[finish:]
    compile(result, str(SCRIPT), 'exec')
    return result


def update(restore=False):
    if SCRIPT.is_symlink() or BACKUP.is_symlink():
        raise ValueError('unexpected link')
    current = SCRIPT.read_bytes()
    original = BACKUP.read_bytes() if BACKUP.exists() else current
    replacement = patched(original)
    if not restore:
        active()
    if current not in (original, replacement):
        raise ValueError('FFS script changed, preserve edits')
    desired = original if restore else replacement
    if current == desired:
        return
    if not BACKUP.exists():
        with BACKUP.open('xb') as out:
            out.write(original)
    with tempfile.NamedTemporaryFile(dir=SCRIPT.parent, delete=False) as out:
        out.write(desired)
    shutil.copymode(SCRIPT, out.name)
    os.replace(out.name, SCRIPT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--install', action='store_true')
    group.add_argument('--restore', action='store_true')
    update(parser.parse_args().restore)
