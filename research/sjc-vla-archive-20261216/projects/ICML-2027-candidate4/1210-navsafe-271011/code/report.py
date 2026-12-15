"""Render the accepted NavSafe score and its matched baseline comparison."""
from datetime import datetime,timezone
from html import escape
from pathlib import Path
import json
import os


HOME=Path(__file__).resolve().parents[1]
ROOT=HOME/'runtime/edge-external/navsafe'
OUT=HOME.parent/'doc/work-output'/HOME.name
BASE=HOME.parent/'1202-vla-action-head/runtime/edge-external/navsafe/human-final-a/matched-with-b/complete.json'


def link(path,label):
    return f'<a href="{escape(os.path.relpath(path,OUT))}">{escape(label)}</a>'


def table(headers,rows):
    def row(tag,cells):
        return '<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in cells)+'</tr>'
    return '<table><thead>'+row('th',headers)+'</thead><tbody>'+''.join(row('td',cells) for cells in rows)+'</tbody></table>'


def publish():
    proof=ROOT/'full/complete.json'
    candidate=json.loads(proof.read_text())
    previous=json.loads(BASE.read_text())['aggregate']
    if candidate['status']!='NAVSAFE_280_SINGLE_271011_B_COMPLETE' or not candidate['same_initial_observation'] or candidate['scenes']!=280:
        raise ValueError('The complete paired benchmark is required')
    score=f"{candidate['driving_score']:.6f}"
    delta=f"{candidate['paired_delta']:+.6f}"
    ci=candidate['recording_bootstrap_ci95']
    rows=[('271011 单候选头 B',score,candidate['scored'],candidate['successes'])]
    for key,label in [('proposal-ensemble-se2-mean','原六候选 B04'),('winner','原 64 槽赢家基线'),('expert','G2 原生专家')]:
        q=previous[key]
        rows.append((label,f"{q['DS']:.6f}",q['scored'],q['successes']))
    outcomes=table(('结局','场景数'),sorted(candidate['termination'].items()))
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/'index.html'
    path.write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>271011 单候选头的 NavSafe-∞ 评测</title><style>
body{{margin:0;background:#f2f6f3;color:#15362a;font:16px/1.65 system-ui,sans-serif}}main{{max-width:1050px;margin:auto;padding:28px 18px;display:grid;grid-template-columns:155px minmax(0,1fr);gap:36px}}
nav{{align-self:start;position:sticky;top:24px;border-left:3px solid #0b6e53;padding-left:13px}}nav a{{display:block;color:#096d50}}h1{{font-size:clamp(28px,4vw,42px);line-height:1.2}}h2{{margin-top:38px}}p.lead{{padding:14px;background:#def2e5;border-left:4px solid #1e7a5c}}
table{{background:white;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{padding:8px 11px;text-align:center;border-bottom:1px solid #e6eee9}}th{{background:#175940;color:white}}td:first-child,th:first-child{{text-align:left}}a{{color:#096d50}}@media(max-width:650px){{main{{display:block}}nav{{position:static}}}}
</style><main><nav aria-label="目录"><a href="#score">全量成绩</a><a href="#outcomes">回合结局</a><a href="#protocol">协议和回执</a></nav><article>
<h1>271011 单候选头的 NavSafe-∞ 评测</h1><p>核验时间 {datetime.now(timezone.utc).isoformat(timespec='minutes')}</p>
<section id="score"><h2>全量成绩</h2><p class="lead">271011 单候选头 B 的 Driving Score 为 <strong>{score}</strong>。单头与原六头 B04 在 {candidate['paired_scenes']} 个同场可评分回合的平均差为 <strong>{delta}</strong>，按源录制重采样的 95% 区间为 [{ci[0]:+.4f}, {ci[1]:+.4f}]。</p>
{table(('策略','Driving Score','可评分','成功场景'),rows)}</section>
<section id="outcomes"><h2>回合结局</h2><p>280 场全部验收，其中 {candidate['unscorable']} 场有明确的原生不可评分回执。</p>{outcomes}</section>
<section id="protocol"><h2>协议和回执</h2><p>采用固定 G2 骨干、271011 的生成与打分权重，以及人类参考头 270993。B 延续双列筛选 ε=0.008、插值 α=1/3。指定作业 dlc1eyurd7t0qa1g 通过公共主计算池运行。评估采用团队实验性 PPU 渲染和 NavSafe 原生评分器，沿用 280 场、seed 0、LQR 和 120 秒仿真上限。</p>
<p>{link(HOME/'PLAN.md','实验计划')} · {link(proof,'全量验收')} · {link(ROOT/'full/paired-scenes.csv','逐场配对成绩')} · {link(ROOT/'engineering/complete.json','DSW 真场景冒烟')} · {link(BASE,'历史 B04 和参考基线')}</p></section></article></main></html>''',encoding='utf-8')
    return path


if __name__=='__main__':
    print(publish())
