"""Merge independent verifier receipts, list untried candidates, leave operator result blank."""
import argparse
import csv
from pathlib import Path
import json
from skills import load, digest, validated


def summarize(root, select=False):
    request=load(root/'request.json')
    layout=load(root/'layout.json')
    ranks=load(root/'screen.json')['ranked']
    rows=[]
    accepted=[]
    for branch in [root,*sorted((root/'branches').glob('*'))]:
        events=branch/'stages.jsonl'
        if not events.exists():
            continue
        history=[]
        for line in events.read_text().splitlines():
            if not line.strip():
                continue
            event=json.loads(line)
            history.append(event)
            rows.append([branch.name,event['event'],event.get('active',event.get('candidate',event.get('parent',''))),
                         ', '.join(event['remaining']),event.get('resumed_at',''),
                         (event.get('report') or {}).get('error','')])
        actions=sorted((branch/'trials').glob('action_*'))
        index=0
        for event in history:
            if event['event']!='verify' or index>=len(actions):
                continue
            action=actions[index]
            index+=1
            if not (action/'receipt.json').exists():
                break
            receipt=load(action/'receipt.json')
            if receipt['verification']['accepted'] is not True:
                continue
            name=event['active']
            entry=load(action/'entry.json')
            replays=[action/'independent/action_0001']
            if index<len(actions):
                nxt=actions[index]
                if (nxt/'entry.json').exists() and load(nxt/'entry.json')==entry:
                    replays.append(nxt)
                    index+=1
            for replay in replays:
                if not (replay/'receipt.json').exists():
                    continue
                fresh=load(replay/'receipt.json')
                if replay.parent.name=='independent':
                    rows.append([branch.name,'independent',name,name if fresh['verification']['accepted'] else '',
                                '',(fresh.get('report') or {}).get('error','')])
                if fresh['verification']['accepted'] is not True:
                    continue
                choice=dict(name=name,entry=entry,scene_digest=layout['scene_digest'],
                     request_digest=digest(request),receipts=[receipt['result_path'],fresh['result_path']],
                     repeats=[20,21],entry_digest=digest(entry))
                accepted.append((ranks.index(name.split('-')[0]),name,choice))
                break
    if select and accepted:
        _,name,choice=min(accepted,key=lambda x:x[:2])
        dest=root/'accepted.json'
        if not dest.exists():
            pending=root/'pending.json'
            pending.write_text(json.dumps(choice,indent=2))
            validated(root,pending)
            pending.replace(dest)
        print('Selection locked:',load(dest)['name'])
    if (root/'accepted.json').exists():
        rows.append(['all','selected',load(root/'accepted.json')['name'],load(root/'accepted.json')['name'],'',''])
    if (root/'robot/progress.json').exists():
        for stage in load(root/'robot/progress.json'):
            rows.append(['robot','returned',stage,'','',''])
    with (root/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['队列','事件','方案或工序','剩余方案','恢复调用编号','仿真失败原因'])
        writer.writerows(rows)
    print('Accepted pairs:',[name for _,name,_ in accepted])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--select',action='store_true')
    a=p.parse_args()
    summarize(a.root.resolve(),a.select)
