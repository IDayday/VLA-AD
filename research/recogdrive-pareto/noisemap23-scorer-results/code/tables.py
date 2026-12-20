"""Regenerate human-readable tables from aggregate exports only."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(s):
    return json.loads((root/(s+'.json')).read_text())
def link(t,k):
    return f'[{t}]({t}/actual-{k}.json)'
def row(*cells):
    lines.append('| '+' | '.join(map(str,cells))+' |')
def header(*names):
    row(*names)
    row('---',*(['---:']*(len(names)-1)))
def signed(v):
    return f'{v:+.2f}'.replace('-','−')
def interval(v):
    return f'{signed(v[0])} [{v[1]:.2f}, {v[2]:.2f}]'.replace('-','−')
lines=['# 真实生成、预算对照与选点','',
       '单位为分或百分点。单元格中的区间为按 13 条日志配对重抽的 95% 区间。每个新配置单次生成 512 条或多选一生成 8,192 条，各回放 512 条交付轨迹。延时为毫秒，含并发与冷启动，不含视觉编码与模拟器。F、W、WS 下限均相对 D0。W 为通过且兑现请求的比例，WS 为乘以该指示量后对所有场景取平均的 S，W90 另要求 S 至少 90。方向与舒适列为失效分数，按 100 减对应指标均值计算。','']
runs=read('runs')['fits']
for k in [1,16]:
    lines.extend(['## '+('单次生成' if k==1 else '十六选一'),''])
    docs={t:read(f'{t}/actual-{k}') for t,d in runs.items() if str(k) in d['live']}
    base=docs['FullParts']['levels']
    header('配置','S','R','F','W','WS','W90','NC','DAC','TTC','进度','方向失效','舒适失效','P50 / P95')
    for t in ['D0','V3','FullR','IL','A','mse-1']+(['mse-16','direct-16'] if k==16 else [])+list(docs):
        v=docs[t]['levels'][t] if t in docs else base[t]
        vals=[f'{v[m][0]:.2f}' if m in v else '—' for m in ['S','R','F','W','WS','W90','NC','DAC','TTC','P']]
        fails=[f'{100-v[m][0]:.2f}' if m in v else '—' for m in ['direction','comfort']]
        elapsed=' / '.join(str(round(x*1000)) for x in docs[t]['seconds_p50_p95']) if t in docs else '—'
        row(link(t,k) if t in docs else t,*vals,*fails,elapsed)
    ref='mse-1' if k==1 else 'direct-16'
    lines+=['','### 交付差和保护判定','']
    header('配置','相对 '+ref,'相对 A','相对 D0','F 下限','W 下限','WS 下限','保护通过')
    for t,d in docs.items():
        b=d['differences']
        row(t,*(interval(b[n]['S']) for n in (ref,'A','D0')),*(signed(b['D0'][n][1]) for n in ['F','W','WS']),'是' if d['guards']['D0'] else '否')
    lines+=['','### 同期配对','']
    header('前者减后者','S 差及区间','F 差','W 差','W90 差','进度差')
    for t,d in docs.items():
        for name,b in d['differences'].items():
            if name not in docs:continue
            row(t+' − '+name,interval(b['S']),*(signed(b[m][0]) for m in ['F','W','W90','P']))
    lines+=['']
lines+=['## 仅用内验证选点','',
        '单轨与多选一分别取最高硬选择分数，平手取早。步数含预训练。耗时为训练进程墙钟分钟，峰值为框架分配显存 GiB。各组训练曲线、数据剂量与配置见各目录，权重指纹见 [runs.json](runs.json)。','']
header('训练配置','种子','主训练帧','总步数','单轨步','单轨 S','多选一步','多选一 S','分钟','GiB')
for t,rec in runs.items():
    f=read(t+'/fit')
    b=f['best']
    c=f['config']
    m=rec['timing']
    row(f'[{t}]({t}/fit.json)',c['seed'],c['train'],c['steps']+c['pre_steps'],b['one']['step'],f"{b['one']['S']:.2f}",b['pool']['step'],f"{b['pool']['S']:.2f}",f"{m['seconds']/60:.1f}",f"{m['peak_allocated']/2**30:.2f}")
lines+=['','## 同一候选池的诊断','',
        '捕获率指选中有资格的高分候选的比例，分母为池内存在此类候选的日志等权频率。错选零分和低分分别要求池内有 90 分候选且交付为零或低于 60 分。前四丢失与前四可救均按全部场景统计。强制兑现成本允许无 W 时退回池内最高分。','']
header('配置','S','选类损失','类内损失','门控净损失','进度净损失','有 W','强制兑现成本','S90 捕获','W90 捕获','错选零分','错选低分','前四丢失','前四可救')
for t in runs:
    if not (root/t/'pool.json').exists():continue
    d=read(t+'/pool')
    for n in [d['primary']]+([t.replace('Dense','FullParts')] if t in ['Dense37','Dense71'] else []):
        v=d['levels'][n]
        capture=d['capture_pct'][n]
        row(f'[{t if n==d["primary"] else n}]({t}/pool.json)',*(f'{v[m][0]:.2f}' for m in ['S','class_loss','within_loss','net_gate_loss','net_progress_loss','has_W','forced_W_cost']),*(f'{capture[m][0]:.2f}' for m in ['S90','W90']),*(f'{v[m][0]:.2f}' for m in ['avoidable_zero','avoidable_low','missed_top4','reachable_top4']))
(root/'TABLES.md').write_text('\n'.join(lines)+'\n')
