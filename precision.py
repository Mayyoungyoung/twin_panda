"""Leave one pass out to compare estimators. No ground truth or hardware access."""
import csv
import json
from pathlib import Path
import numpy as np
from skills import load,PASSES


def collect(views,cycles):
    return [r for r in views.values() if r['cycle'] in cycles]


def offsets(rows):
    estimates=[]
    for a in rows:
        if a['cross']:
            continue
        for b in rows:
            if not b['cross'] or b['region']!=a['region'] or b['cycle']!=a['cycle']:
                continue
            for key in a['xy'].keys() & b['xy'].keys():
                if key.startswith('post') or key=='wipe':
                    continue
                estimates.append(np.linalg.solve(np.subtract(b['rotation'],a['rotation']),
                                                 np.subtract(b['xy'][key],a['xy'][key])))
    if not estimates:
        raise ValueError('orthogonal views required for held-out comparison')
    return np.median(estimates,axis=0)


def position(view,name,bias):
    xy=view['xy']
    if name in ('guide_base','end_stop'):
        tag='rail' if name=='guide_base' else 'stop'
        if tag+'1' not in xy:
            return None
        p,q=np.asarray(xy[tag+'1']),np.asarray(xy[tag+'2'])
        center=(p+q)*.5
        if tag=='rail':
            if 'post0' not in xy:
                return None
            pts=np.stack([p,q]+[xy[f'post{i}'] for i in range(4)])
            center=pts.mean(0)
            template=np.array([[-32,0],[32,0],[-46.23,-15.23],[-46.23,15.23],
                               [46.23,-15.23],[46.23,15.23]])
            u,_,vt=np.linalg.svd(template.T@(pts-center))
            center+=92*(u@vt)[1]
    else:
        key={'wipe_tool':'wipe','pin_right':'pin1','pin_left':'pin2'}.get(name,name)
        if key not in xy:
            return None
        center=np.asarray(xy[key])
    return center-np.asarray(view['rotation'])@bias


def candidates(rows,name,bias):
    obs=[(v,position(v,name,bias)) for v in rows]
    obs=[(v,p) for v,p in obs if p is not None]
    plain=sorted([(v['xyz'][2],p) for v,p in obs if not v['cross']],key=lambda t:t[0])
    cross=[p for v,p in obs if v['cross']]
    values=np.array([p for _,p in obs])
    if len(values)<2:
        raise ValueError('missing comparison data '+name)
    results={'median':np.median(values,axis=0),'mean':np.mean(values,axis=0)}
    if len(plain)==2 and plain[1][0]-plain[0][0]>.005:
        results.update(near=plain[0][1],far=plain[-1][1])
    if cross:
        results['cross']=cross[0]
    return values,results


def evaluate(root):
    views=load(root/'localization.json')['views']
    if len(views)!=len(PASSES)*9:
        return None
    rows=[]
    for cycle in PASSES:
        reference=collect(views,set(PASSES)-{cycle})
        held=collect(views,{cycle})
        for name in load(root/'scene.json')['poses_base_mm_deg']:
            region=('rail' if name=='guide_base' else 'handle' if name in ('handle','wipe_tool') else 'parts')
            bias=offsets([r for r in reference if r['region']==region])
            ref=np.median(candidates(reference,name,bias)[0],axis=0)
            for method,value in candidates(held,name,bias)[1].items():
                rows.append(dict(part=name,held_out=cycle,method=method,
                                 x_mm=value[0],y_mm=value[1],xy_difference_mm=np.linalg.norm(value-ref)))
    with (root/'precision.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Compare methods only on identical part/pass pairs.
    groups={m:{(r['part'],r['held_out']):r['xy_difference_mm'] for r in rows if r['method']==m}
            for m in ('near','far','cross','median','mean')}
    common=set.intersection(*(set(g) for g in groups.values()))
    metrics={}
    if common:
        for m,table in groups.items():
            x=np.array([table[key] for key in sorted(common)])
            metrics[m]=dict(n=len(x),median_mm=np.median(x),p95_mm=np.percentile(x,95),max_mm=x.max())
    summary=dict(note='Held-out XY consistency only. No independent absolute ground truth.',
                 comparable=metrics)
    (root/'precision.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('Cross-pass consistency',metrics,flush=True)
    return summary


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    evaluate(p.parse_args().root)
