"""Publish a compact threshold table at the beginning of the rolling Chinese report."""
from html import escape
import re
from residual_panel import ROOT,read

report=ROOT.parent/'doc/work-output/1202-vla-action-head/index.html'
scores=read(ROOT/'results/benchmark-scoreboard/all-benchmarks.json')['benchmarks']
html=report.read_text()
labels={'NAVTEST PDMS':'NAVSIM v1 PDMS','NAVTEST single-stage ePDMS':'NAVSIM v2 单阶段 ePDMS','NavHard two-stage ePDMS':'NavHard 双阶段 ePDMS'}
current_keys=('official independent requests','frozen current-observation policies')
rows=[]
for k,label in labels.items():
    d=scores[k];units=d['observed_max_by_input']
    available=[units[n] for n in current_keys if n in units]
    x=max(available,key=lambda r:r['score']) if available else None
    online=units.get('persistent previous decisions')
    def entry(r):
        if r is None:return '待完整验收'
        return f'<span title="{escape(r["family"]+" / "+r["policy"],quote=True)}">{r["score"]:.3f}</span>'
    rows.append([label,entry(x),entry(online),f'{d["threshold"]:g}', '达委托线' if d['protocols_reaching_preferred'] else '未达'])
h=scores['HUGSIM HD-Score'];rows.extend([['HUGSIM HD-Score',f'{h["score"]:.4f}，较 IL +{h["difference"]:.4f}' if 'score' in h else '待完整验收','另组在队',
     '0.45 且 Δ ≥ 0.02','达委托线' if h.get('passes') else '未达' if 'score' in h else '待评'],
    ['NavSafe-∞ Driving Score','缺少已验收的原生渲染端','—','50 且 Δ ≥ 3','尚无分数'],
    ['AlpaSim 场景分','875 场景完整试验在队','—','非 Alpamayo ≥ 0.60','待完整验收']])
header=['委托指标','独立请求或当前观测','跨调用保存上次决定','首选门槛','结果']
table='<div class="flow"><table><thead><tr>'+''.join('<th>'+a+'</th>' for a in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+a+'</td>' for a in r)+'</tr>' for r in rows)+'</tbody></table></div>'
s='<section id="targets"><h2>哪些完整评测已达到委托门槛？</h2><p>NAVSIM 单元格列出该输入条件下已验收 VLA 策略的最高观测值。数值可能来自不同的预先登记策略，模型和原始分数可在逐策略表复核。独立列使用当前视觉信息或标准请求可见历史，原始时间戳重建另表说明。</p>'+table+'<p><a href="../../../1202-vla-action-head/results/benchmark-scoreboard/navsim.csv">逐策略正式成绩</a> · <a href="../../../1202-vla-action-head/results/benchmark-scoreboard/all-benchmarks.json">六项委托标准与来源</a></p></section>'
html=re.sub(r'<section id="targets">.*?</section>','',html,flags=re.S)
html=html.replace('<section id="standard-request">',s+'\n<section id="standard-request">',1)
if 'href="#targets"' not in html:html=html.replace('<a href="#standard-request">','<a href="#targets">六项指标验收</a><a href="#standard-request">',1)
m=ROOT/'results/metric-first-history-v1/TEST/summary.json'
if m.exists():
    t=read(m)['results']['v2.2']['individual_scores']
    intro=f"同一驾驶 VLM 和动作头，在完整 NAVTEST 独立处理四帧请求时取得 {100*t['request-metric-first']:.3f} ePDMS，连续运行并保存本分支上一决定时取得 {100*t['online-metric-first']:.3f}。两个工作点均由开发集选定。"
    zh=ROOT/'results/metric-first-history-v1/NAVHARD/summary.json'
    if zh.exists():
        h=read(zh)['results']['v2.2']['individual_scores']
        intro+=f" 同两策略的 NavHard 双阶段成绩分别为 {100*h['request-metric-first']:.3f} 和 {100*h['online-metric-first']:.3f}。"
    html=re.sub(r'(<header>.*?<p class="lead">).*?(</p>)',lambda m:m.group(1)+intro+m.group(2),html,count=1,flags=re.S)
report.write_text(html)
