"""Generate a portable offline survey report in Chinese from an existing run."""
import base64
import json
from pathlib import Path
from html import escape
from skills import load

NAMES={'guide_base':'导轨底座','end_stop':'挡板','carriage':'滑块','handle':'手柄环',
       'pin_right':'右销','pin_left':'左销','pin_left_holder':'左销筒',
       'pin_right_holder':'右销筒','wipe_tool':'擦拭件'}
METHODS={'near':'近景','far':'远景','cross':'正交视角','median':'多视角中位数','mean':'多视角均值'}


def render(root):
    doc=load(root/'sync.json')
    views=load(root/'localization.json')['views']
    poses=doc['parts']
    stats=(doc.get('consistency') or {}).get('comparable',{})
    bars=''
    for method,metrics in sorted(stats.items(),key=lambda pair:pair[1]['median_mm']):
        value,p95=metrics['median_mm'],metrics['p95_mm']
        bars+=f'<tr><td>{METHODS[method]}</td><td><meter min="0" max="{max(1,max(v["median_mm"] for v in stats.values()))}" value="{value}"></meter> {value:.3f}</td><td>{p95:.3f}</td></tr>'
    rows=''
    for k,pose in poses.items():
        x,y,z=[v*1000 for v in pose['base_xyz_m']]
        yaw=pose['yaw_base_deg']
        angle='旋转对称' if k.startswith('pin') or k=='handle' else f'{yaw:.3f}°'
        rows+=f'<tr><td>{NAMES[k]}</td><td>{x:.3f}</td><td>{y:.3f}</td><td>{z:.1f}</td><td>{angle}</td></tr>'
    omitted=''.join(f'<li>{escape(name)} · {escape(k)} · {escape(reason)}</li>'
                    for name,v in views.items() for k,reason in (v.get('omitted') or {}).items())
    image=base64.b64encode((root/'digital_twin/parts.png').read_bytes()).decode('ascii')
    note=('同一部件、同一轮次且五种方法都有结果时才纳入比较。每种方法共 '
          +str(next(iter(stats.values()))['n'])+' 组。' if stats else '该回放缺少完整的多轮数据。')
    title='真机开局同步' if doc['live'] else '仅离线回放'
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>双目同步报告</title>
<style>
body{{margin:auto;max-width:1100px;padding:3vw;font:16px/1.65 system-ui,sans-serif;background:#f1f5f6;color:#152c3f}}
header{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}}
section,details{{background:white;border:1px solid #d0dfe2;border-radius:16px;padding:20px;margin-bottom:18px;overflow:auto}}
main{{display:grid;grid-template-columns:45fr 55fr;gap:18px}}
h1,h2,p{{margin:0 0 12px}}h2{{font-size:19px}}p,small{{color:#4d6574}}img{{width:100%;border-radius:8px}}
table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:7px 4px;border-bottom:1px solid #e5edef;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}th{{color:#526779}}meter{{width:45%;accent-color:#008478}}
summary{{cursor:pointer;color:#006f6d}}@media(max-width:820px){{main{{display:block}}}}
</style>
<header><h1>{title} · 双目定位</h1><small>{escape(root.name)}</small></header>
<p>{len(views)} 个视点 · {3*len(views)} 对双目图 · {len(poses)} 个物体</p>
<main><section><h2>MuJoCo 初始场景</h2><img alt="仿真工位俯视图" src="data:image/png;base64,{image}">
<p>图为数字孪生渲染。木板上的零件直立放置，销筒沿用对应销的中心。高度依据支撑面和 CAD。</p></section>
<section><h2>基座系位姿 · mm</h2><table><thead><tr><th>部件</th><th>X</th><th>Y</th><th>Z 约束</th><th>偏航</th></tr></thead>
<tbody>{rows}</tbody></table></section></main>
<section><h2>跨轮 XY 差异 · mm，越小越一致</h2>
<p>每次留一轮，以另外两轮估计相机偏差并建立参考。{note}数值反映重复性，不能据此认定绝对误差或装配间隙。</p>
<table><thead><tr><th>方法</th><th>中位数</th><th>第 95 百分位</th></tr></thead><tbody>{bars}</tbody></table>
<p>每个视角先取三帧中位数，剔除不符合几何约束的观测，再按轮均值等权融合。下方可展开查看被排除的特征。</p></section>
<details><summary>未采用的局部观测</summary><ul>{omitted or '<li>无</li>'}</ul></details></html>"""
    (root/'sync_report.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    render(p.parse_args().root)
