"""Offline stereo and grasp audit. Never writes a motion target or calibration."""
from pathlib import Path
import argparse
import json
import numpy as np
from skills import load
from precision import offsets

# Match the existing surface convention in fusion.one_view.
HEIGHT={'rail1':12,'rail2':12,'stop1':36,'stop2':36,'pin1':61,'pin2':61,
        'carriage':68,'handle':16, **{'post'+str(i):23 for i in range(4)}}
PROBES=('pin1','rail1','pin2','rail2','stop1','stop2')


def observations(root):
    views=load(root/'localization.json')['views']
    ext=np.loadtxt(root/'camera/T_ee_cam.txt')
    records=[]
    for name,v in views.items():
        ee=np.array(load(root/'camera'/name/'state.json')[0]['O_T_EE'])
        origin=(ee@ext)[:3,3]*1000
        R=np.asarray(v['rotation'])
        for k,xy in v['xy'].items():
            if k not in HEIGHT:
                continue
            z=np.asarray(v['plane']['coeff'])@np.r_[xy,1.]+HEIGHT[k]
            # First-order image-plane registration. Intercept at 450 mm
            # avoids interpreting extrapolation to zero range as calibration.
            delta=np.asarray(xy)-origin[:2]
            A=np.column_stack([R,(origin[2]-z-450.)*R,delta,[-delta[1],delta[0]]])
            records.append((k,v['cycle'],v['region'],np.asarray(xy),A,name))
    return views,records


def fit(rows):
    # Eliminate unknown static XY centers by within-feature differencing.
    X=[]; y=[]
    for k in sorted({x[0] for x in rows}):
        group=[x for x in rows if x[0]==k]
        a=np.array([x[4] for x in group]); b=np.array([x[3] for x in group])
        X.extend(a-a.mean(0)); y.extend(b-b.mean(0))
    X=np.vstack(X); y=np.concatenate(y)
    if np.linalg.matrix_rank(X)!=6:
        raise ValueError('insufficient multi-view geometry')
    # Anchor scale to independently visible 64 mm pairs. A withheld pin or
    # hole is never used to learn this model's scale or angular corrections.
    hits={(name,k):p for k,t,r,p,a,name in rows}
    pitch=[np.linalg.norm(p-hits[n,k[:-1]+'2']) for (n,k),p in hits.items()
           if k in ('stop1','rail1') and (n,k[:-1]+'2') in hits]
    if not pitch or not 60<np.median(pitch)<68:
        raise ValueError('missing or implausible CAD span')
    scale=1-64./np.median(pitch)
    w=np.linalg.lstsq(np.delete(X,4,axis=1),y-X[:,4]*scale,rcond=None)[0]
    return np.insert(w,4,scale)


def compare(views,records):
    if {v['cycle'] for v in views.values()}!={1,2,3}:
        raise ValueError('three survey passes required')
    out=[]
    for cycle in (1,2,3):
        train=[v for v in views.values() if v['cycle']!=cycle]
        bias={r:offsets([v for v in train if v['region']==r]) for r in ('parts','rail')}
        for key in PROBES:
            w=fit([row for row in records if row[1]!=cycle and row[0]!=key])
            points=[row for row in records if row[0]==key]
            if len({x[5] for x in points if x[1]==cycle})<2:
                raise ValueError(f'missing multi-view observations for {key} in pass {cycle}')
            for method in ('regional','range'):
                xy=[(k,t,p-(a[:,:2]@bias[reg] if method=='regional' else a@w),name)
                    for k,t,reg,p,a,name in points]
                ref=np.mean([p for k,t,p,n in xy if t!=cycle],axis=0)
                held=[p for k,t,p,n in xy if t==cycle]
                out.append(dict(feature=key,held_out=cycle,method=method,
                                single=[float(np.linalg.norm(p-ref)) for p in held],
                                mean=float(np.linalg.norm(np.mean(held,axis=0)-ref))))
    return out

def summary(rows):
    metrics={}
    for method in ('regional','range'):
        vals=[r for r in rows if r['method']==method]
        metrics[method]={}
        for mode in ('single','mean'):
            errors=np.hstack([r[mode] for r in vals])
            metrics[method][mode]=dict(n=len(errors),median_mm=float(np.median(errors)),
                                       p95_mm=float(np.percentile(errors,95)))
    return metrics


def pin_projection(root):
    # Evaluate nominal tip placement under a rigid, initially upright grasp.
    # No actual TCP-to-tip calibration, slip or post-placement observation.
    folder=root/'after_stop'
    info=load(folder/'pin1/localization.json')
    feedback=load(folder/'feedback.json')
    commands=load(folder/'commands.json')
    grasp=next(c['step'] for c in commands if c['action']=='grasp')
    observed=next(x for x in feedback if x['step']==grasp and x['held'])
    approach=min((x for x in feedback if x['label']=='fit pin1' and x['held']),
                 key=lambda x:x['measured'][2][3])
    g=np.array(observed['measured'])
    a=np.array(approach['measured'])
    target=np.array(info['target'])
    tip0=np.r_[info['pickup'],0.]
    tip=1000*a[:3,3]+a[:3,:3]@g[:3,:3].T@(tip0-1000*g[:3,3])
    raw=np.mean(load(root/'scene.json')['quality']['rail1']['pass_means_mm'],axis=0)
    return dict(step=approach['step'],fitted_rail_hole_mm=target.tolist(),
                direct_rail_hole_mm=raw.tolist(),rigid_tip_xy_mm=tip[:2].tolist(),
                commanded_vs_direct_mm=float(np.linalg.norm(target-raw)),
                tip_vs_commanded_mm=float(np.linalg.norm(tip[:2]-target)),
                tip_vs_direct_mm=float(np.linalg.norm(tip[:2]-raw)),
                measured_ee_vs_commanded_mm=float(np.linalg.norm(a[:2,3]*1000-target)))


def audit(root):
    import csv
    views,records=observations(root)
    rows=compare(views,records)
    metrics=summary(rows)
    coeff=fit(records)
    positions={}
    for k in PROBES:
        points=[p-A@coeff for key,_,_,p,A,_ in records if key==k]
        positions[k]=np.mean(points,axis=0)
    spans={k:float(np.linalg.norm(positions[k+'1']-positions[k+'2'])) for k in ('stop','rail')}
    q=load(root/'scene.json')['quality']
    used={k:np.mean(q[k]['pass_means_mm'],axis=0) for k in PROBES}
    base={k:float(np.linalg.norm(used[k+'1']-used[k+'2'])) for k in ('stop','rail')}
    result=dict(offline_only=True,metrics=metrics,fit_parameters=coeff.tolist(),
                original_pitch_mm=base,constrained_pitch_mm=spans)
    if (root/'after_stop/pin1/localization.json').exists() and (root/'after_stop/feedback.json').exists():
        if any(x['label']=='fit pin1' and x['held'] for x in load(root/'after_stop/feedback.json')):
            result['pin']=pin_projection(root)
    with (root/'pose_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['特征','留出轮次','方法','三视角融合差异 mm','单视角差异列表 mm'])
        for r in rows:
            w.writerow([r['feature'],r['held_out'],r['method'],r['mean'],json.dumps(r['single'])])
    (root/'pose_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    audit(p.parse_args().root.resolve())
