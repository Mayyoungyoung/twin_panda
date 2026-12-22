"""Read-only run audit. Does not open a camera, contact FCI or select a program."""
import argparse
import csv
import json
from pathlib import Path

PARTS = dict(carriage='滑块', end_stop='挡板', pin_right='右销', pin_left='左销', handle='手柄')
REAL = dict(carriage='滑块', stop='挡板', pin1='右销', pin2='左销', handle='手柄')
EVENTS = dict(twin='场景就绪', deepseek='生成', MLP='初筛排序', verify='仿真开始',
              rollout='仿真结束', repair='修复入队', fresh_draw='独立复验',
              selected='本队列入选', no_selection='队列结束')
UNITS = dict(height_offset='m', force='N', force_stop='N', press_force='N',
             pin_command_depth_m='m', pin_press_extra_m='m', speed='m/s', yaws='rad')


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf8')) if path.is_file() else default


def table(path, header, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


def details(root, entries):
    history, changes, results = [], [], {}
    for folder in [root, *sorted((root/'branches').glob('*'))]:
        log = folder/'stages.jsonl'
        if not log.exists():
            continue
        queue = '主队列' if folder == root else folder.name
        index = 0
        parents, failures = dict(entries), {}
        for line in log.read_text(encoding='utf8').splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            event = e['event']
            name = e.get('active') or e.get('candidate') or e.get('parent') or ''
            if event == 'selected':
                name = e['remaining'][0]
            result = e.get('result') or {}
            verdict = ''
            report = e.get('report') or {}
            if event in ('rollout', 'fresh_draw'):
                index += 1
                path = folder/'trials'/f'action_{index:04d}'
                receipt = read(path/'receipt.json', {})
                report = report or receipt.get('report') or {}
                if event == 'rollout':
                    parents[name] = read(path/'entry.json', parents.get(name))
                    failures[name] = report
                verdict = {True:'通过',False:'未通过',None:'未判定'}[result['accepted']]
                results.setdefault((queue, name), {})[event] = verdict
            if event == 'verify':
                results.setdefault((queue, name), {})
            failure = result.get('failure_call')
            part = ''
            if failure is not None and parents.get(name):
                calls = parents[name]['assembly_plan_ir']['calls']
                if 0 <= failure < len(calls):
                    part = calls[failure]['roles'].get('manipulated', '')
            pending = e.get('untested', e['remaining'])
            history.append([queue, EVENTS.get(event, event), name, verdict, PARTS.get(part,part),
                            failure, report.get('skill'), report.get('error'), e.get('resumed_at'),
                            ', '.join(pending), ', '.join(c['name'] for c in e.get('children', []))])
            if event != 'repair':
                continue
            ref = parents[name]
            old = {(x['call'], x['parameter']): x['value'] for x in ref.get('pilot_edits', [])}
            for child in e['children']:
                for edit in child['edit']:
                    call, key, value = edit['call'], edit['parameter'], edit['value']
                    if old.get((call, key)) == value:
                        continue
                    node = ref['assembly_plan_ir']['calls'][call]
                    previous = node['arguments'].get(key, {}).get('value', '默认')
                    failed = failures.get(name, {})
                    if previous == '默认' and call == failed.get('failed_call'):
                        previous = (failed.get('measured_failure') or {}).get('params',{}).get(key,previous)
                    part = node['roles'].get('manipulated', '')
                    changes.append([queue, name, child['name'], PARTS.get(part,part),
                                    call, node['skill'], key, old.get((call,key),previous), value,
                                    UNITS.get(key,''), child['start'], child['p'], child['seconds']])
    for row in changes:
        trial = results.get((row[0], row[2]))
        row.extend(['未试' if trial is None else trial.get('rollout','无回执'),
                    (trial or {}).get('fresh_draw','')])
    return history, changes, results


def generate(root):
    screen = read(root/'screen.json')
    llm = read(root/'deepseek.json')
    entries = {c['name']: c for c in read(root/'request.json')['candidates']}
    history, changes, results = details(root, entries)
    table(root/'repairs.csv',
          ['队列','父方案','子方案','部件','修改调用','技能','参数','原值','新值','单位','恢复调用','模型分值','预计秒','仿真','复验'],
          changes)
    rows = []
    for i, options in enumerate(llm['answer']['plans']):
        name = f'P{i:02d}'
        score = next((s for s in screen['rows'] if s['name'] == name), {})
        rank = screen['ranked'].index(name)+1 if name in screen['ranked'] else ''
        rows.append([name, json.dumps(options), rank, score.get('p'), score.get('seconds'),
                     score.get('priority'), score.get('reject','')])
    table(root/'ranking.csv', ['方案','滑块、挡板、右销、左销、手柄选项','顺序','模型分值','预计秒','优先级','剔除原因'], rows)
    choice = read(root/'accepted.json') or read(root/'selected.json')
    name = ''
    if choice:
        path = Path(choice['receipts'][0])
        # The label in the event log identifies the repair lineage, unlike the
        # simulator's internal name, which may have an atomic_ prefix.
        if 'branches' in path.parts:
            source = path.parts[path.parts.index('branches')+1]
            source_folder = root/'branches'/source
        else:
            source, source_folder = '主队列', root
        selected = read(source_folder/'selected.json')
        if selected and selected['entry_digest'] == choice['entry_digest']:
            name = next(h[2] for h in history if h[0]==source and h[1]=='本队列入选')
        else:
            name = choice.get('name', choice['entry']['name'])
    meta = read(root/'robot/run.json', {})
    progress = read(root/'robot/progress.json', {})
    calls = read(root/'robot/commands.json', [])
    obs = read(root/'robot/feedback.json', [])
    repeats = [x for x in obs if x.get('label')=='stationary stop recheck']
    if repeats:
        rechecked={x['step'] for x in repeats}
        table(root/'stationary.csv',['指令编号','测量','Z偏差 mm','Fz N','开口 mm','采用复测'],
              [[x['step'],x['label'],x['delta_mm'][2],x['wrench'][2],x['width']*1000,
                x.get('recheck_accepted','')] for x in obs if x['step'] in rechecked])
    passed = [q+' / '+n for (q,n),r in results.items() if r.get('rollout')=='通过']
    double = [q+' / '+n for (q,n),r in results.items()
              if r.get('rollout')==r.get('fresh_draw')=='通过']
    text = ['# 闭环装配实验记录', '', f'本轮目录 `{root.name}`，使用模型 `{llm["model"]}`。',
            '编号从 0 开始。各队列独立排队，分支内未尝试的子方案保留在队列中。', '',
            '| 阶段 | 方案 |', '|---|---|']
    for stage, names in [('候选生成',[r[0] for r in rows]), ('MLP 排序',screen['ranked']),
                         ('仿真首验通过',passed), ('独立复验也通过',double), ('最终选用',[name] if name else [])]:
        text.append('| '+stage+' | '+('、'.join(names) or '暂无')+' |')
    text.extend(['', '## 逐队列状态', '', '主队列与独立仿真可能包含相同的初始方案。下表按队列分别记录，未试不等于淘汰。', '',
                 '| 队列 | 已启动验证 | 仿真未通过 | 复验未通过 | 队列余项 |',
                 '|---|---|---|---|---|'])
    for q in dict.fromkeys(h[0] for h in history):
        attempts = {n:r for (queue,n),r in results.items() if queue==q}
        pending = next(h[9] for h in reversed(history) if h[0]==q)
        miss = ['、'.join(n for n,r in attempts.items() if r.get(test)=='未通过')
                for test in ('rollout','fresh_draw')]
        text.append('| '+' | '.join(x or '—' for x in [q,'、'.join(attempts),*miss,pending])+' |')
    incomplete = [q+' / '+n for q,_,n,v,*_ in history if v=='未判定']
    if incomplete:
        text.append('\n以下验证没有给出通过或失败判定，未计入通过数或失败数。\n\n'+'、'.join(incomplete))
    text.extend(['', '## 仿真失败与修复', ''])
    for q,event,n,v,part,failure,skill,error,*_ in history:
        if v != '未通过':
            continue
        text.append(f'- {q} / {n}，{event}，{part}，调用 {failure}，{skill or ""}。`{error or "未记录具体原因"}`')
        children = [r for r in changes if r[:2]==[q,n]] if event=='仿真结束' else []
        for row in children:
            value = f'{row[8]} {row[9]}'.strip()
            text.append(f'  - {row[2]} 修改调用 {row[4]} 的 {row[6]}，从 {row[7]} 改为 {value}，从调用 {row[10]} 恢复。仿真{row[13]}'+('，复验'+row[14] if row[14] else '')+'。')
        if not children:
            text.append('  - 本次未产生新的修复分支。')
    text.extend(['','## 真机指令记录','',
        '真机复用工位技能和限速。上面的修复参数作用于仿真，抓取、接触及上孔释放以真机映射和指令日志为准。',
        '', '已回 HOME 的工序为 '+('、'.join(REAL[k] for k in progress) or '暂无')+'。',
        f'控制会话状态为 {meta.get("status","未开始")}，指令记录共 {len(calls)} 条。',meta.get('reason',''),
        '', '真机成败由现场人员另行记录。', '',
        '[初筛明细](ranking.csv) · [每步队列](queue.csv) · [每次修复](repairs.csv)'])
    if name:
        history.append(['汇总','最终选用',name,'','','','','','',name,''])
    for stage, action in progress.items():
        history.append(['真机','已回 HOME',name,'',REAL[stage],'','',
                        '现场确认落座' if action.get('confirmed_from_outside') else '','',name,''])
    if meta.get('status')=='interrupted':
        history.append(['真机','控制会话中断',name,'',calls[-1]['stage'] if calls else '',
                        '','',meta.get('reason',''),'','',''])
        landing = read(root/'robot/stop_landing.json', {}).get('checks', [])
        latest={x['step']:x for x in repeats}
        descent = [latest[x['step']] if x.get('recheck_accepted') else x
                   for x in obs if x.get('label')=='fit stop']
        if landing and len(landing)==len(descent):
            data = [[x['step'], x['delta_mm'][2], x['wrench'][2], x['width']*1000,
                     min(g['corner_clearance_mm']), min(g['corner_gap_mm']), g['contact'], g['narrowing']]
                    for x,g in zip(descent,landing)]
            table(root/'stop_descent.csv',
                  ['指令编号','Z偏差 mm','Fz N','开口 mm','预测最小侧向余量 mm','预测最小竖向余量 mm','接触判据触发','开口收窄'],
                  data)
            step,dz,fz,width,side,gap,contact,narrow = data[-1]
            text.extend(['','### 挡板下落观测', '',
                f'末次下落指令为 {step}，Z 向偏差 {dz:.4f} mm，Fz 为 {fz:.3f} N，开口 {width:.3f} mm。',
                f'接触判据{"已" if contact else "未"}触发，夹爪{"出现" if narrow else "未出现"}收窄。'
                f'刚性夹持模型估计最小侧向余量 {side:.3f} mm。无法仅据此判定碰柱或落座。',
                '[逐步观测](stop_descent.csv)'])
    if repeats:
        text.append('[挡板原地复测记录](stationary.csv)')
    home = read(root/'closeout/home.json')
    release = read(root/'closeout/released.json')
    ret = read(root/'closeout/return/run.json', {})
    if home and release and ret.get('status')=='complete':
        text.extend(['','### 中断后独立收尾','',
            f'原地松爪后开口 {release["width"]*1000:.2f} mm。分段上退并回 HOME 后，'
            f'控制器状态为 {home["mode"]}，夹持反馈为 {home["is_grasped"]}，'
            f'关节相对 HOME 的最大偏差为 {home["max_joint_error_rad"]:.6f} rad，'
            f'静止外力矩峰值 {home["external_torque_peak_nm"]:.3f} N·m。',
            '收尾单独记录，原装配会话仍保留中断状态。'
            '[释放记录](closeout/released.json) · [回位记录](closeout/home.json)'])
        history.extend([['收尾','原地松爪',name,'','','','','','','',''],
                        ['收尾','回 HOME',name,'','','','',home['mode'],'','','']])
    for folder, label in [('after_stop','挡板落座后续跑'),('pin_check','右销低速复核')]:
        path=root/folder
        event=read(path/'run.json')
        if not event:
            continue
        actions=read(path/'commands.json',[])
        feedback=read(path/'feedback.json',[])
        text.extend(['','### '+label,'',
            f'控制会话状态为 {event["status"]}，共 {len(actions)} 条指令。',
            event.get('reason',''),f'[动作记录]({folder}/commands.json) · [反馈记录]({folder}/feedback.json)'])
        if read(path/'initial.json',{}).get('stop_release_confirmed'):
            history.append([label,'现场确认',name,'','挡板','','','松爪后已平稳落座','',name,''])
        for key,action in read(path/'progress.json',{}).items():
            history.append([label,'已回 HOME',name,'',REAL[key],'','',
                            '现场确认落座' if action.get('confirmed_from_outside') else '','',name,''])
        if event['status']=='interrupted':
            history.append([label,'控制会话中断',name,'',actions[-1]['stage'] if actions else '',
                            '','',event.get('reason',''),'','',''])
        table(root/(folder+'.csv'),['指令编号','步骤','实测 Z mm','Z偏差 mm','Fz N','开口 mm','夹持反馈'],
              [[x['step'],x['label'],x['measured'][2][3]*1000,x['delta_mm'][2],
                x['wrench'][2],x['width']*1000,x['held']] for x in feedback])
    end=root/'pin_closeout'
    home=read(end/'home.json',{})
    release=read(end/'released.json',{})
    if (read(end/'return/run.json',{}).get('status')=='complete'
            and release.get('held') is False and home.get('is_grasped') is False):
        text.extend(['','### 右销中断后收尾','',
            f'原地松爪，上退并回 HOME。开口 {home["width_mm"]:.2f} mm，控制器状态为 {home["mode"]}，'
            f'空爪静止外力矩峰值 {home["external_torque_peak_nm"]:.3f} N·m。'
            '回位只记录设备状态，装配结果由现场记录。',
            '[右销释放](pin_closeout/released.json) · [回位核验](pin_closeout/home.json)'])
        history.extend([['右销收尾','原地松爪',name,'','右销','','','夹持反馈为空','','',''],
                        ['右销收尾','回 HOME',name,'','右销','','',home['mode'],'','','']])
    table(root/'queue.csv',
          ['队列','事件','方案','仿真判定','故障或执行部件','失败调用','技能','失败原因或现场确认','恢复调用','尚待验证或本阶段保留','新增方案'],
          history)
    (root/'trial_record.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    generate(parser.parse_args().root.resolve())
