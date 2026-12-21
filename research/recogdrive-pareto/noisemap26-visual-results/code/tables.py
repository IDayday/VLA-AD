"""Render a complete comparison with denominators; no model selection."""
import sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
tier=sys.argv[1]
d=root/tier
read=lambda p:json.loads((d/p).read_text())
src={'pilot':'inner-19.json','dense':'inner-19.json'}[tier]
data=read(src)
runs=read('runs.json')
names=['parent','state','vlm','current','history','visual','sides']
def fmt(val,ci=False):
    if val is None: return '—'
    v,lo,hi=val
    result=f'{v:.2f}'
    if ci and lo is not None and hi is not None:result+=f' [{lo:.2f}, {hi:.2f}]'
    return result
def table(rows):
    for i,row in enumerate(rows):
        print('| '+' | '.join(map(str,row))+' |')
        if i==0:print('|'+ '---|'*len(row))
    print()
print('#',{'pilot':'先导实验','dense':'单种子主实验'}[tier],'内验证\n')
print(f'[配对汇总]({tier}/{src}) · [训练回执]({tier}/runs.json) · [视觉输入]({tier}/camera.json)\n')
print('1,646 帧，20 条日志。按帧先平均三轮换的实得分，再等权平均日志。父模型为',data['parent'],'。内验证用于选点，区间不修正选点偏差。严重错选指同池有 ≥90 分候选但所选 <60 分。新增严重错选给出父模型未犯、该组新犯的占比。得回和退分分别计正负变化对全体场景的平均贡献。\n')
levels=data['levels']
for keys in [('S','F','W','WS','W90','severe','new_collapse'),('delta','rescue_delta','mid_delta','rest_delta','gained','given_back','bias','mae')]:
    table([['输入',*keys]]+[[a]+[fmt(levels[a][k]) for k in keys] for a in names])
print('## 同池判对率与支持率\n\n每格为判对率 / 支持率（%）。所有比较共用父模型定义的高分对。各组只在满足相应限制的场景中计算，详见[指标实现](../noisemap26-visual-scorer/metrics26.py)。\n')
for keys in [('parent80','polar','same','cross'),('NC','DAC_nc','TTC_gate','EP')]:
    table([['输入',*keys]]+[[a]+[fmt(levels[a]['pair_'+k])+' / '+fmt(levels[a]['pair_'+k+'_support']) for k in keys] for a in names])
print('## 配对变化与 95% 区间\n\n按日志重抽 10,000 次。第一行是事先指定的主比较。判对率以百分点计。\n')
keys=['S','pair_parent80','pair_TTC_gate','pair_DAC_nc','new_collapse']
delta=data['deltas']
order=['history_minus_current']+[k for k in delta if k!='history_minus_current']
table([['前者减后者',*keys]]+[[k.replace('_minus_',' − ')]+[fmt(delta[k][x],True) for x in keys] for k in order])
print('## 各次拟合\n\n从头训练。按内验证 S 最高选点，同分取早。耗时覆盖单个拟合进程及其验证，不含图像提取与最终配对复算。峰值为 PyTorch 统计。\n')
rows=[['组及种子','最佳步数','最佳 S','末次 S','分钟','分配 / 保留 GiB']]
for key,r in runs.items():
    f=read(key+'/fit.json')
    t=r['time']
    rows.append([f'[{key}]({tier}/{key}/fit.json)',f['best']['step'],round(data['by_seed'][key],3),round(f['history'][-1]['S'],3),round(t['seconds']/60,1),f"{t['allocated']/2**30:.2f} / {t['reserved']/2**30:.2f}"])
table(rows)
