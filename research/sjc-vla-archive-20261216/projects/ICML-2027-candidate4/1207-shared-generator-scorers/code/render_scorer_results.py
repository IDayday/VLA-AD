"""Publish the common-generator results and matched scorer removals."""
from datetime import datetime,timezone
from html import escape
import os

from scorer_actor import HOME, PRIOR, SCORERS, read


OUT=HOME.parent/'doc/work-output'/HOME.name
METRICS=('v1','v2','navhard','hug')
COLUMNS=('v1 PDMS','v2 ePDMS','NavHard','HUGSIM')


def table(columns,rows):
    def line(tag,values):
        return '<tr>'+''.join(f'<{tag}>{value}</{tag}>' for value in values)+'</tr>'
    return '<div class="scroll"><table><thead>'+line('th',columns)+'</thead><tbody>'+''.join(line('td',row) for row in rows)+'</tbody></table></div>'


def values(row):
    return [f'{row[key]:.6f}' for key in METRICS]


def link(path,title):
    return f'<a href="{escape(os.path.relpath(path,OUT))}">{escape(title)}</a>'


def publish():
    result=read(HOME/'results/complete.json')
    prior=read(PRIOR/'results/complete.json')['selected']['scores']
    choice=result['selected']
    common=choice['configuration']
    drops=result['ablation']
    selection=[[key[1:],*values(choice['all_generators'][key]),'入选' if key==choice['name'] else ''] for key in choice['order']]
    subsets=[]
    marginal=[]
    for row in drops.values():
        active=row['configuration']['scorers']
        removed=[seed for seed in SCORERS if seed not in active]
        if row['configuration']['generator']!=common['generator'] or row['configuration']['reference']!=common['reference']:
            raise ValueError('The scorer comparison did not control its generator and reference')
        delta=[f'{row["changes"][k]:+.6f}' for k in METRICS]
        subsets.append(['、'.join(map(str,active)),'、'.join(map(str,removed)),
                        *[f'{v}<br><small>{d}</small>' for v,d in zip(values(row['scores']),delta,strict=True)]])
        if len(removed)==1:
            marginal.append([str(removed[0]),*[f'{-row["changes"][key]:+.6f}' for key in METRICS]])
    if len(subsets)!=6 or len(marginal)!=3:
        raise ValueError('Expected all six controlled scorer subsets')
    OUT.mkdir(exist_ok=True,parents=True)
    target=OUT/'index.html'
    target.write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>固定生成器的三打分器消融</title><style>
body{{margin:0;background:#f3f6f2;color:#17332a;font:16px/1.65 system-ui,sans-serif}}main{{max-width:1160px;margin:auto;padding:28px 18px;display:grid;grid-template-columns:165px minmax(0,1fr);gap:30px}}
nav{{align-self:start;position:sticky;top:24px;border-left:3px solid #0b6e53;padding-left:13px}}nav a{{display:block;color:#096d50}}h1{{font-size:clamp(28px,4vw,42px);line-height:1.2}}h2{{margin-top:38px}}p.lead{{padding:14px;background:#def2e5;border-left:4px solid #1e7a5c}}.scroll{{overflow-x:auto;border:1px solid #d6e3dc;border-radius:8px}}table{{background:white;border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}td,th{{padding:8px 11px;text-align:center;border-bottom:1px solid #e6eee9}}th{{background:#175940;color:white}}td:first-child,th:first-child{{text-align:left}}small{{color:#3f6253}}a{{color:#096d50}}@media(max-width:650px){{main{{display:block}}nav{{position:static}}}}
</style><main><nav aria-label="目录"><a href="#selection">生成器选择</a><a href="#subsets">六组打分器消融</a><a href="#marginal">各打分器边际贡献</a><a href="#evidence">协议和回执</a></nav><article>
<h1>固定生成器的三打分器消融</h1><p>快照 {datetime.now(timezone.utc).isoformat(timespec='minutes')}</p>
<section id="selection"><h2>共同生成器的选择</h2><p class="lead">入选生成器 {common['generator']}，参考头 {common['reference']}。每次规划只生成一批 64 条候选，三份冻结的打分网络分别对同一个候选特征张量打分。</p>
<p>固定生成器后，单留 271011 的 v1 和 v2 最高，三个打分器一起用时 NavHard 最高，单留 271072 的 HUGSIM 观察值最高。</p>
{table(('生成器',*COLUMNS,'状态'),selection)}
<p>三个生成器使用相同的打分器集合和参考头，按四项达标数与 v1/v2 平均分选择，随后比较 NavHard 与 HUGSIM。表内成绩来自用于选型的同一批测试场景。</p>
{table(('三打分器基准',*COLUMNS),[['原来各用自身生成器',*values(prior)],['本轮共用入选生成器',*values(choice['scores'])]])}</section>
<section id="subsets"><h2>六组打分器消融</h2><p>固定生成器、候选特征、参考头及 A/B 读出。每组按各打分器所选轨迹做原有融合。成绩下方为相对本轮三打分器基准的变化。</p>
{table(('保留打分器','移除打分器',*COLUMNS),subsets)}</section>
<section id="marginal"><h2>各打分器的边际贡献</h2><p>向另外两个打分器补回该打分器后的分数变化。</p>{table(('补回的打分器',*COLUMNS),marginal)}</section>
<section id="evidence"><h2>协议和回执</h2><p>A 检验 NAVTEST v1，B 检验 NAVTEST v2、NavHard 和 HUGSIM。NAVTEST 各 12,146 条，NavHard 5,912 条，HUGSIM 436 场同初态闭环。HUGSIM 使用各臂相同的固定分片和原生 50 毫秒 iLQR 控制限时，实测控制时序会引入回合波动。</p>
<p>北京时间 10:58–12:21 的 83 个对齐分钟内，三台 DLC 的平均算力利用率为 45.0%、48.8%、61.7%，覆盖 CPU 评分与场景分片收尾。{link(HOME/'records/utilization/20261207T0258Z-0421Z/summary.json','平台读数')}</p>
<p>{link(HOME/'PLAN.md','实验计划')} · {link(HOME/'results/complete.json','完整配置和原生分数')} · {link(HOME/'records/numeric-smoke.json','共同候选输入的工程核验')} · {link(HOME/'records/hug-invariant-generator.json','提前选种的枚举回执')} · {link(HOME/'inputs/hug-layout.json','固定闭环分片')} · {link(PRIOR/'results/hugsim/concurrency/controller-replay.json','iLQR 控制时序回放')}</p></section></article></main></html>''',encoding='utf-8')
    return target


if __name__=='__main__':
    print(publish(),flush=True)
