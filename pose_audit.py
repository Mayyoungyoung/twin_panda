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


def outward_axis(scene):
    fixture=scene['fixture']
    wall=-np.asarray(fixture['along'],float)
    anchor=np.array(scene['poses_base_mm_deg']['guide_base'][:2])
    if (wall.shape!=(2,) or not np.isclose(np.linalg.norm(wall),1.)
            or not (np.array(fixture['center_mm'])-anchor)@wall>0):
        raise ValueError('invalid guide direction')
    return wall


def pin_axis_audit(root,views,records,grasp,approach,target,pickup):
    """Signed along-track comparison. Positive points from slider to outer stop.
    Keep the measured trajectory fixed and vary the assumed object locations.
    This is neither a measured error nor an offset for execution.
    """
    wall=outward_axis(load(root/'scene.json'))
    rotation=approach[:3,:3]@grasp[:3,:3].T
    def tip(p):
        return (1000*approach[:3,3]+rotation@(np.r_[p,0.]-1000*grasp[:3,3]))[:2]
    def gap(p,hole):
        return float((hole-tip(p))@wall)
    bias=load(root/'localization.json')['registration']['bias_mm']
    features=('pin1','rail1')
    by_feature={}
    by_side={}
    methods=('plane','raw_stereo','range')
    diagnostics={}
    for key in features:
        # Exclude the evaluated feature when fitting a range model.
        coeff=fit([row for row in records if row[0]!=key])
        points=[]
        sides=[]
        for k,cycle,reg,p,A,n in records:
            if k!=key:
                continue
            b=np.asarray(views[n]['bursts'][k])
            if b.shape!=(3,7) or not np.isfinite(b).all():
                raise ValueError('missing burst evidence '+n)
            correction=A[:,:2]@bias[reg]
            points.append([p-correction,np.median(b[:,2:4],axis=0)-correction,p-A@coeff])
            sides.append(views[n]['side'])
            diagnostics[n]=(np.max(np.linalg.norm(b[:,:2]-p,axis=1)),
                            np.median(b[:,6]),np.median(b[:,5]))
        by_feature[key]=np.mean(points,axis=0)
        direction=wall if key=='rail1' else wall@rotation[:2,:2]
        # Group by viewpoint across cycles. This captures bias hidden when
        # the same three orientations are averaged in every pass.
        by_side[key]={side:dict(zip(methods,(np.mean(np.asarray(points)[np.array(sides)==side],
                                axis=0)-by_feature[key])@direction)) for side in sorted(set(sides))}
    variants={label:gap(p,h) for label,p,h in zip(
        methods,by_feature['pin1'],by_feature['rail1'])}
    # In a second hypothesis the head centers at the measured grasp XY.
    centered=gap(1000*grasp[:2,3],target)
    # Further sensitivity test: pin axis follows local EE +Z down to the board.
    vertical=1000*grasp[2,3]
    tool_tip=1000*approach[:2,3]+vertical*approach[:2,2]
    samples=np.array(list(diagnostics.values()))
    return dict(outward_axis_xy=wall.tolist(),jaw_y_dot_outward=float(wall@approach[:2,1]),
                projected_hole_minus_rigid_tip_mm=gap(pickup,target),
                observed_rail_minus_model_mm=float((by_feature['rail1'][0]-target)@wall),
                alternate_hole_minus_tip_mm=variants,
                view_group_minus_mean_outward_mm=by_side,
                centered_vertical_hypothesis_mm=centered,
                tool_axis_hypothesis_mm=float((target-tool_tip)@wall),
                max_frame_distance_to_view_median_mm=float(samples[:,0].max()),
                median_signed_stereo_height_minus_plane_cad_mm={
                    key:float(np.median([d[1] for n,d in diagnostics.items()
                                         if key in views[n]['bursts']])) for key in features},
                max_median_pair_disagreement_mm=float(samples[:,2].max()),
                caveat='All projections are conditional. No upper-hole or held-tip observations.')


def pin_projection(root,views,records):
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
    return dict(step=approach['step'],
                axis=pin_axis_audit(root,views,records,g,a,target,info['pickup']),
                fitted_rail_hole_mm=target.tolist(),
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
            result['pin']=pin_projection(root,views,records)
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
