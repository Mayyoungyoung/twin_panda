"""Optional parallel independent full draw for an already queued program."""
import sys
from verify import Path, prep, digest, make_scene, runtime_v2, ResidentTwin, Semaphore


def replay(root, action):
    request=prep.read(root/'request.json')
    layout=prep.read(root/'layout.json')
    if digest(layout)!=request['explicit_layout_sha256']:
        raise ValueError('scene mismatch')
    entry=prep.read(action/'entry.json')
    runtime_v2.make_scene=lambda seed,path,**kw: make_scene(layout,path)
    worker=ResidentTwin(action/'independent',request,21,request['runtime_sha256'],Semaphore(1))
    try:
        print(worker.full(entry,21,budget=1800)['verification'])
    finally:
        worker.close()


if __name__=='__main__':
    replay(*[Path(a).resolve() for a in sys.argv[1:]])
