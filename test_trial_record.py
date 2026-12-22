"""Offline lineage checks. No hardware or simulator dependencies."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from trial_record import generate


class TestTrialRecord(unittest.TestCase):
    def test_repair_parentage_and_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def save(relative, data):
                target = root/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(data), encoding='utf8')
            save('deepseek.json', dict(model='test',answer=dict(plans=[[0]*5])))
            save('screen.json', dict(rows=[dict(name='P00')],ranked=['P00']))
            call = dict(roles=dict(manipulated='carriage'),skill='estimate_grasp',
                        arguments=dict(height_offset=dict(value=0)))
            entry = dict(name='P00', assembly_plan_ir=dict(calls=[call]))
            save('request.json',dict(candidates=[entry]))
            first = dict(call=0,parameter='height_offset',value=.007)
            second = dict(call=0,parameter='height_offset',value=.002)
            save('trials/action_0002/entry.json',dict(entry, pilot_edits=[first]))
            log = []
            def event(kind, **kwargs):
                kwargs.setdefault('remaining', [])
                log.append(dict(event=kind, **kwargs))
            for name, edit in [('P00',first),('P00-r1',second)]:
                event('verify',active=name)
                event('rollout',candidate=name,result=dict(accepted=False,failure_call=0),
                      report=dict(skill='approach',error='collision'))
                event('repair',parent=name,children=[dict(name=name+'-r1',edit=[edit],start=0,p=.3,seconds=4.)])
            final = 'P00-r1-r1'
            event('verify',active=final)
            for k in ('rollout','fresh_draw'):
                event(k,candidate=final,result=dict(accepted=True))
            event('selected',remaining=[final],untested=['P00-r2'])
            save('selected.json',dict(entry_digest='test',receipts=['trials/action_0003/result.json']))
            (root/'stages.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in log))
            save('robot/progress.json',dict(carriage=dict(last_command=18)))
            generate(root)
            with (root/'repairs.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.reader(f))
            self.assertEqual(rows[2][7:9],['0.007','0.002'])
            self.assertEqual(rows[2][-2:],['通过','通过'])
            with (root/'queue.csv').open(encoding='utf-8-sig') as f:
                queue=list(csv.reader(f))
            self.assertEqual(queue[-3][9],'P00-r2')
            self.assertEqual(queue[-2][2],final)
            self.assertEqual(queue[-1][4],'滑块')
            self.assertIn('真机成败由现场人员另行记录', (root/'trial_record.md').read_text(encoding='utf8'))
            save('robot/run.json',dict(status='interrupted',reason='stopped'))
            save('robot/commands.json',[dict(stage='stop')])
            save('robot/feedback.json',[dict(label='fit stop',step=1,delta_mm=[0,0,.23],
                                            wrench=[0,0,.4],width=.023)])
            save('robot/stop_landing.json',dict(checks=[dict(corner_clearance_mm=[.4]*4,
                 corner_gap_mm=[5]*4,contact=True,narrowing=False)]))
            save('closeout/released.json',dict(width=.035))
            save('closeout/return/run.json',dict(status='complete'))
            save('closeout/home.json',dict(mode='kIdle',is_grasped=False,
                 max_joint_error_rad=.0004,external_torque_peak_nm=1.5))
            generate(root)
            self.assertTrue((root/'stop_descent.csv').exists())
            with (root/'queue.csv').open(encoding='utf-8-sig') as f:
                queue=list(csv.reader(f))
            self.assertEqual([r[1] for r in queue[-3:]],['控制会话中断','原地松爪','回 HOME'])
            (root/'branches/P01').mkdir(parents=True)
            (root/'branches/P01/stages.jsonl').write_text(json.dumps(dict(
                event='rollout',candidate='P01',result=dict(accepted=None),remaining=[])))
            generate(root)
            self.assertIn('未判定', (root/'queue.csv').read_text(encoding='utf-8-sig'))


if __name__=='__main__':
    unittest.main()
