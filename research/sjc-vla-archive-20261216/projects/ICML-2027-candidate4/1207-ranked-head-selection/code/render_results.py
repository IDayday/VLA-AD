"""Render the checked original-head selection and removals as a single experiment report."""
from datetime import datetime,timezone
from html import escape
from pathlib import Path
import os

from selected_actor import BASE, HOME, PROJECT, read, selection


OUT=PROJECT/'doc/work-output'/HOME.name
PROTOCOLS=('v1','v2','navhard','hug')
HEADS=('A v1 PDMS','B v2 ePDMS','B NavHard','B HUGSIM')


def table(head,rows):
    def line(tag,values):
        return '<tr>'+''.join(f'<{tag}>{v}</{tag}>' for v in values)+'</tr>'
    return '<div class="scroll"><table><thead>'+line('th',head)+'</thead><tbody>'+''.join(line('td',row) for row in rows)+'</tbody></table></div>'


def link(path,title):
    return f'<a href="{escape(os.path.relpath(path,OUT))}">{escape(title)}</a>'


def values(scores,delta=None):
    out=[]
    for k in PROTOCOLS:
        if k not in scores:
            out.append('未测'); continue
        result=f'{scores[k]:.6f}'
        if delta is not None:
            result+=f'<br><small>{delta[k]:+.6f}</small>'
        out.append(result)
    return out


def concurrency_section():
    path=HOME/'results/hugsim/concurrency/complete.json'
    if not path.is_file(): return ''
    result=read(path)
    first,second=result['timing']
    rows=[]
    for case,data in result['scenes'].items():
        scores=data['official_scores']
        rows.append([escape(case), *map(str,data['frames']), f"{scores[0]['hdscore']:.6f}",
                     f"{scores[1]['hdscore']:.6f}", '一致' if data['same_trace'] else '有差异',
                     f"{data['max_plan_difference']:.6g}"])
    identical=sum(data['same_raw_scores'] for data in result['scenes'].values())
    repeat=path.parent/'repeat-1/complete.json'
    replay=path.parent/'controller-replay.json'
    diagnosis=''
    if repeat.is_file() and replay.is_file():
        key='kitti360/scene-250_450-easy-00'
        observed=read(repeat)['scenes'][key]
        controller=read(replay)
        error=max(max(case['maximum_control_errors']) for case in controller['cases'].values())
        single,four,repeated=observed['hdscore']
        diagnosis=f'''<p>八场的首帧 VLM 特征一致，首次差异均出现在相同规划轨迹和自车状态之后的 iLQR 控制。原生 iLQR 受 50 毫秒墙钟限制。关闭诊断回放的时间限制后，从自车状态还原求解输入，两个实得控制都可与不同迭代匹配，最大误差 {error:.2g}。最大分差场景 {key} 的初次单进程、四进程、复跑单进程 HD-Score 分别为 {single:.6f}、{four:.6f}、{repeated:.6f}。</p><p>{link(replay,'iLQR 迭代回放')} · {link(repeat,'同进程数前两场复跑')}</p>'''
    mean_one,mean_four=[row['hdscore'] for row in result['scores']]
    return f'''<section id="parallel"><h2>HUGSIM 单卡并发一致性</h2><p>同一 DSW 物理卡和入选 B 配置各重跑八场，四个数据来源各两场。原生评分的所有分项逐场完全一致 <strong>{identical}/{len(rows)}</strong>，平均 HD-Score 分别为 {mean_one:.6f} 和 {mean_four:.6f}。单进程耗时 {first['seconds']:.1f} 秒，四进程耗时 {second['seconds']:.1f} 秒。按 1、4 进程顺序各跑一次，含程序启动和模型载入。</p>
{table(('场景','1 进程帧数','4 进程帧数','1 进程 HD-Score','4 进程 HD-Score','逐帧记录','最大轨迹差'),rows)}
<p>{link(path,'逐场原生评分、控制差和计时')}</p>{diagnosis}</section>'''


def publish():
    done=read(HOME/'results/complete.json')
    ordered=read(HOME/'results/selection/open.json')
    winner=done['selected']
    baseline=winner['configuration']
    compare=[]
    for name in ordered['ordered']:
        seats=selection()[name]
        metrics=dict(ordered['scores'][name])
        early=HOME/'results/hugsim'/f'selection-{name}'/'full/complete.json'
        if early.is_file(): metrics['hug']=read(early)['scores']['hdscore']
        metrics=winner['finalists'].get(name,metrics)
        mark='入选' if name==winner['name'] else '闭环候选' if name in winner['finalists'] else '提前实测' if early.is_file() else ''
        compare.append([str(seats['seeds'][-1]),str(seats['reference']),*values(metrics),mark])
    removal=[]
    for name,row in done['ablation'].items():
        cfg=row['configuration']
        seats=cfg['seeds']; missing=[str(seed) for seed in baseline['seeds'] if seed not in seats]
        if cfg['reference']!=baseline['reference'] or len(seats) not in (1,2):
            raise ValueError('The requested fixed-reference removals are incomplete')
        removal.append(['、'.join(map(str,seats)),'、'.join(missing),*values(row['scores'],row['changes'])])
    if len(compare)!=12 or len(removal)!=6:
        raise ValueError('The report lacks requested comparisons')
    OUT.mkdir(exist_ok=True,parents=True)
    seed='、'.join(map(str,baseline['seeds']))
    baseline_original={'v1':94.58727460040164,'v2':92.96121286766281,'navhard':43.298102985382184,'hug':.45198954957732657}
    (OUT/'index.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第 1 组的三候选单参考选择</title><style>
body{{margin:0;background:#f3f6f2;color:#17332a;font:16px/1.65 system-ui,sans-serif}}main{{max-width:1160px;margin:auto;padding:28px 18px;display:grid;grid-template-columns:165px minmax(0,1fr);gap:30px}}
nav{{align-self:start;position:sticky;top:24px;border-left:3px solid #0b6e53;padding-left:13px}}nav a{{display:block;color:#096d50}}h1{{font-size:clamp(28px,4vw,42px);line-height:1.2}}h2{{margin-top:38px}}p.lead{{padding:14px;background:#def2e5;border-left:4px solid #1e7a5c}}.scroll{{overflow-x:auto;border:1px solid #d6e3dc;border-radius:8px}}table{{background:white;border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}td,th{{padding:8px 11px;text-align:center;border-bottom:1px solid #e6eee9}}th{{background:#175940;color:white}}td:first-child,th:first-child{{text-align:left}}small{{color:#3f6253}}a{{color:#096d50}}@media(max-width:650px){{main{{display:block}}nav{{position:static}}}}
</style><main><nav aria-label="目录"><a href="#choice">选择结果</a><a href="#grid">12 组筛选</a><a href="#drop">六组候选头消融</a>{'<a href="#parallel">单卡并发一致性</a>' if (HOME/'results/hugsim/concurrency/complete.json').is_file() else ''}<a href="#refs">回执</a></nav><article>
<h1>第 1 组的三候选单参考选择</h1><p>快照 {datetime.now(timezone.utc).isoformat(timespec='minutes')}</p>
<section id="choice"><h2>选择结果</h2><p class="lead">三个候选头为 {seed}，参考头为 {baseline['reference']}。A、B 共用这套原权重头集和相应的原读出参数。</p>
{table(('配置',*HEADS),[['原六候选三参考',*values(baseline_original)], ['三候选单参考',*values(winner['scores'])]])}</section>
<section id="grid"><h2>12 组筛选</h2><p>271011 和 271012 固定。其余四个候选种子与三个参考种子逐一配对，先跑三个开环指标，排名靠前的三组再跑 HUGSIM。排序先比较原门槛达标项数，再比较 v1/v2 平均分和 NavHard，最终纳入真实 HUGSIM。表中的入选成绩是在这批测试场景上选择后观察到的分数。</p>
{table(('第三候选种子','参考种子',*HEADS,'状态'),compare)}</section>
<section id="drop"><h2>六组候选头消融</h2><p>每组使用入选的单个参考头，冻结原权重，仅改变参与推理的候选头。分数下方为相对三候选基准的变化。v1 和 v2 各覆盖 12,146 条原生输入，NavHard 覆盖 5,912 条，HUGSIM 重跑 436 场闭环回合。</p>
{table(('保留候选','移除候选',*HEADS),removal)}</section>
{concurrency_section()}
<section id="refs"><h2>回执</h2><p>{link(HOME/'PLAN.md','实验计划')} · {link(HOME/'results/complete.json','完整分数和配置')} · {link(BASE,'原始权重及哈希')} · {link(HOME/'records/numeric-smoke.json','真实输入上的精度核验')} · {link(HOME/'results/selection/open.json','完整开环排名')}</p><p>三台 DLC 同时跑 HUGSIM 的北京时间 09:05–09:18 窗口中，平台的 13 个对齐分钟均值依次为 81.3%、76.7%、82.6%。从 08:55 到 10:21 的 86 个对齐分钟覆盖了等待 CPU 评分和闭环静态分片收尾，均值为 41.2%、39.4%、42.5%。{link(HOME/'records/utilization/20261207T0105Z-0118Z/summary.json','闭环窗口')} · {link(HOME/'records/utilization/20261207T0055Z-0221Z/summary.json','全轮正式计算窗口')}</p></section>
</article></main></html>''',encoding='utf-8')
    return OUT/'index.html'


if __name__=='__main__':
    print(publish(),flush=True)
