"""Full-task MuJoCo verification queue. No FCI imports or API credentials."""
from planner import prep, log, Scorer, PAPER, make_scene, digest, Path, argparse
from experiments.real.sliding_table_20261123.phase import StageTwin, program_key
from experiments import runtime_v2
from simbench.value.provenance_v12 import fingerprint
from e3_twin import ResidentTwin
from multiprocessing import Semaphore
from time import monotonic


def verify(root, budget, repeat, branch=None):
    layout,request,screen=[prep.read(root/(name+'.json')) for name in ('layout','request','screen')]
    if (digest(request)!=screen['request_sha256'] or digest(layout)!=request['explicit_layout_sha256']
        or fingerprint()['sha256']!=request['runtime_sha256']
        or digest(prep.read(root/'scene.json'))!=layout['scene_digest']):
        raise ValueError('inputs changed since screening')
    # ResidentTwin forks the controller process at editable calls. Plug the
    # registered workcell into its scene factory before forking.
    def registered(seed, path, **kwargs):
        if seed!=layout['seed']:
            raise ValueError('wrong scene')
        return make_scene(layout,path)
    runtime_v2.make_scene=registered
    scorer=Scorer(PAPER/'E3/scorer/freeze.json')
    entries={c['name']:c for c in request['candidates']}
    queue={r['name']:(r['priority'],0,None) for r in screen['rows'] if 'priority' in r}
    if branch:
        queue={branch:queue[branch]}
        root=root/'branches'/branch
        root.mkdir(parents=True,exist_ok=False)
    seen={program_key(e) for e in entries.values()}
    twin=ResidentTwin(root/'trials',request,repeat,request['runtime_sha256'],Semaphore(1))
    deadline=monotonic()+budget
    def remaining():
        return sorted(queue,key=lambda k:-queue[k][0])
    try:
        while queue and monotonic()<deadline and not (root/'STOP').exists():
            name=remaining()[0]
            priority,depth,snap=queue.pop(name)
            entry=entries[name]
            log(root,'verify',remaining(),active=name,depth=depth,priority=priority)
            params=dict(keep_checkpoints=depth<2,budget=max(.01,deadline-monotonic()))
            receipt=(twin.suffix(entry,snap,snap['call'],**params) if snap
                     else twin.full(entry,repeat,**params))
            result=receipt['verification']
            log(root,'rollout',remaining(),candidate=name,result=result,report=receipt['report'],
                resumed_at=snap['call'] if snap else None)
            if result['accepted']:
                if (root/'STOP').exists():
                    break
                fresh=twin.full(entry,repeat+1,budget=1800)
                log(root,'fresh_draw',remaining(),candidate=name,result=fresh['verification'])
                if fresh['verification']['accepted']:
                    prep.write(root/'selected.json',dict(entry=entry,scene_digest=layout['scene_digest'],
                        request_digest=digest(request),receipts=[receipt['result_path'],fresh['result_path']],
                        repeats=[repeat,repeat+1],entry_digest=digest(entry)))
                    log(root,'selected',[name],untested=remaining())
                    return True
                continue
            i=result['failure_call']
            calls=entry['assembly_plan_ir']['calls']
            if depth>=2 or i is None or not 0<=i<len(calls):
                continue
            stage=calls[i]['roles'].get('manipulated')
            if not stage:
                continue
            repair=StageTwin(layout,dict(request,stage=stage),None,repeat,scorer)
            available={int(k):v for k,v in receipt['snapshots'].items()}
            proposals=repair.repairs(entry,i,receipt['report']['error'],available)
            children=[]
            for child,first,p,t in proposals:
                key=program_key(child)
                if key in seen or first not in available:
                    continue
                seen.add(key)
                cid=name+'-r'+str(len(children)+1)
                entries[cid]=child
                queue[cid]=(float(p/max(.01,t)),depth+1,available[first])
                children.append(dict(name=cid,edit=child['pilot_edits'],start=first,p=float(p),seconds=float(t)))
            log(root,'repair',remaining(),parent=name,children=children,rejected=repair.proposals)
        log(root,'no_selection',remaining())
        return False
    finally:
        twin.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--budget',type=float,default=1800)
    p.add_argument('--repeat',type=int,default=20)
    p.add_argument('--branch')
    a=p.parse_args()
    raise SystemExit(0 if verify(a.out.resolve(),a.budget,a.repeat,a.branch) else 2)
