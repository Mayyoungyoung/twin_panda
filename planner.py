"""Run with the frozen TwinSift venv. This module has no hardware interface."""
import argparse
import getpass
import json
import os
from pathlib import Path
import sys
import urllib.request
from copy import deepcopy

ROOT = Path(__file__).resolve().parent
TWIN = ROOT/'runtime/twin'
sys.path.insert(0,str(TWIN))
from experiments.real.sliding_table_20261123.station import station_layout, write_coordinates, make_scene, HERE, freeze
from experiments.real.sliding_table_20261123.phase import Scorer, PAPER, prep, digest
from simbench.value.plan import PlanIR
from simbench.value.planner_v12 import propose

ORDER = ['carriage','end_stop','pin_right','pin_left','handle']


def log(out, event, remaining, **kw):
    row = dict(event=event, remaining=remaining, **kw)
    with (out/'stages.jsonl').open('a') as f:
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
    print(event, remaining,flush=True)


def build(out):
    source = prep.read(out/'scene.json')
    st = prep.read(HERE/'station.json')
    _, template = station_layout(st)
    x0,y0 = [r[3] for r in template['T_base_corner_nominal'][:2]]
    for part,(x,y,yaw) in source['poses_base_mm_deg'].items():
        targets = [part,part+'_holder'] if part.startswith('pin_') else [part]
        for name in targets:
            st['parts'][name].update(u_m=x0-x/1000,v_m=y0-y/1000,yaw_base_deg=yaw)
    layout, prescription = station_layout(st)
    layout['robot'].update(joints_rad=source['q'],state_measured=True,finger_width_m=source['width'])
    layout.update(source='registered CAD with stereo XY and FCI state', scene_digest=digest(source))
    write_coordinates(layout,prescription,out)
    _,s,_,_ = make_scene(layout,out/'geometry')
    pool,_ = propose(s.decision_observation,cad=s.planning_cad,n=64,seed=layout['seed'],completed=('cleaning',))
    profiles=prep.read(HERE/'commissioning.json')['parts']
    catalog={key:[] for key in ORDER}
    for p in pool:
        for name, choices in catalog.items():
            c=p['choices'][name]
            if c.get('transport_mode','held_insert')!='held_insert':
                continue
            if 'width' in c and abs(c['width']-profiles[name]['grasp_width_m'])>.003:
                continue
            if c not in choices and len(choices)<12:
                choices.append(c)
    if not all(catalog.values()):
        raise ValueError('empty skill catalog')
    template={k:v for k,v in pool[0].items() if k in ('stroke_minimum','source')}
    prep.write(out/'catalog.json',dict(template=template,skills=catalog))
    log(out,'twin',[],live=source['live'],catalog_sizes={k:len(v) for k,v in catalog.items()})


def ask(content):
    key=os.getenv('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek API key: ')
    body=dict(model='deepseek-flash',messages=[dict(role='user',content=content)],
              thinking=dict(type='disabled'),response_format={'type':'json_object'},max_tokens=1700)
    req=urllib.request.Request('https://api.deepseek.com/chat/completions',json.dumps(body).encode(),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=80) as response:
        result=json.load(response)
    return dict(model=result['model'],usage=result.get('usage'),
                answer=json.loads(result['choices'][0]['message']['content']))


def generate(out):
    catalog=prep.read(out/'catalog.json')['skills']
    scene=prep.read(out/'scene.json')['poses_base_mm_deg']
    prompt=('Design 8 distinct Panda slide table assembly programs using one zero-based option index '
            'per stage. Return JSON {"plans":[[0,0,0,0,0],...]} with 8 different arrays. '
            'Only integers from 0 to 11 inclusive, never 12. Keep the given part order. Favor stable centered grasps, feasible '
            'clearances and conservative insertion. Vary all five choices across programs. '
            'The simulator performs full insertion. Base frame x,y mm, yaw degrees: '+json.dumps(scene)+
            ' Ordered parts: '+json.dumps(ORDER)+' Skill catalog SI: '+json.dumps(catalog))
    result=ask(prompt)
    prep.write(out/'deepseek.json',result)
    log(out,'deepseek',['P%02d'%i for i,_ in enumerate(result['answer']['plans'])],model=result['model'])


def screen(out):
    config=prep.read(out/'catalog.json')
    proposals=[]
    rows=[]
    for i,indices in enumerate(prep.read(out/'deepseek.json')['answer']['plans'][:8]):
        name='P%02d'%i
        if (not isinstance(indices,list) or len(indices)!=5 or
            any(type(j) is not int or not 0<=j<len(config['skills'][k]) for k,j in zip(ORDER,indices))):
            rows.append(dict(name=name,reject='invalid index'))
            continue
        choices={k:deepcopy(config['skills'][k][j]) for k,j in zip(ORDER,indices)}
        p=dict(config['template'],name=name,source='deepseek',rationale='bounded skill composition',
               order=ORDER,choices=choices)
        proposals.append(dict(name=name,proposal=p))
    request=freeze(prep.read(out/'layout.json'),dict(candidates=proposals),out)
    scorer=Scorer(PAPER/'E3/scorer/freeze.json')
    seen=set()
    for entry in request['candidates']:
        name=entry['name']
        try:
            PlanIR.from_dict(entry['assembly_plan_ir']).validate()
            signature=digest(entry['assembly_plan_ir']['calls'])
            if signature in seen:
                raise ValueError('duplicate')
            seen.add(signature)
            probability,seconds=scorer.complete(request,entry)
            rows.append(dict(name=name,p=probability,seconds=seconds,priority=probability/max(.01,seconds)))
        except ValueError as exc:
            rows.append(dict(name=name,reject=str(exc)))
    ranked=[r['name'] for r in sorted(rows,key=lambda r:-r.get('priority',-1)) if 'reject' not in r]
    prep.write(out/'screen.json',dict(ranked=ranked,rows=rows,request_sha256=digest(request)))
    log(out,'MLP',ranked,rows=rows)
    if not ranked:
        raise RuntimeError('no admissible programs')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('steps',nargs='+',choices=['build','generate','screen'])
    a=p.parse_args()
    for step in a.steps:
        globals()[step](a.out.resolve())
