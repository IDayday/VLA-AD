"""Render the aggregate-only results with values, paired uncertainty, and costs."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(file):
    return json.loads((root/file).read_text())
runs=read('runs.json')['fits']
data={t:read(t+'/actual-16.json') for t in runs}
diag={t:read(t+'/pool.json') for t in runs}
seeds=read('seeds.json')
def fmt(x):
    return ('%.2f'%x).replace('-','−') if abs(x)>=.005 else '0.00'
def interval(v):
    return fmt(v[0])+' ['+fmt(v[1])+', '+fmt(v[2])+']'
def vals(d,names):
    return [fmt(d[n][0]) for n in names.split()]
out=['# 真实交付与选轨分解','',
    '每帧两键平均，再按 13 条日志等权。区间为配对重抽日志 10,000 次的 95% 百分位区间。分数按百分制，比例按百分数，比例差按百分点。P 用 FullParts，D 用 Dense4096。无后缀为种子 19。每行可点击查看完整区间。','']
def section(h,note=''):
    out.extend(['','## '+h,'',note,''])
def row(*args):
    out.append('| '+' | '.join(map(str,args))+' |')
def header(*args):
    row(*args)
    row('---',*(['---:']*(len(args)-1)))
def link(t,file='actual-16'):
    return f'[{t}]({t}/{file}.json)'
section('主比较的三个种子','每个场景键先对三个锁定的评分器取均值。共享候选和场景，未合并成三倍样本。下表用三个独立评分器的平均交付表现，没有集成选轨。')
header('比较','19 ΔS','37 ΔS','71 ΔS','平均 ΔS','ΔW90','ΔF','ΔW','ΔWS')
for name,d in seeds['paired_mean'].items():
    row(name.replace('_minus_',' − '),*(fmt(x[name]['S'][0]) for x in seeds['by_seed'].values()),
        *(interval(d[k]) if k in d else '—' for k in ('S','W90','F','W','WS')))
section('完整候选自由选轨','S 为实际交付分。F 为五项全过，W 还要求兑现请求，W90 再要求 S 至少 90，WS 为 S × W。执行一致只检查类别。进度、TTC、舒适、方向沿用回放分量。')
header('模型','S','W90','F','W','WS','NC','DAC','进度','TTC','舒适','方向','执行一致')
for t in ('D0','FullParts','Dense4096',*runs):
    if t in runs:v=data[t]['levels'][t]
    else:v=data['P_plain' if t=='FullParts' else 'D_flat']['levels'][t]
    row(link(t) if t in runs else t,interval(v['S']),*vals(v,'W90 F W WS NC DAC P TTC'),
        *(fmt(v[k][0]) if k in v else '—' for k in ('comfort','direction','request_match')))
section('分臂比较','仅用内验证选点。pilot 的 id 和 sham 分别检验不配对的 ID 与固定错配。每项差均为左减右。')
header('配对','ΔS','ΔW90','ΔF','ΔW','ΔWS')
for t,a in data.items():
    for b,d in a['differences'].items():
        if b==runs[t]['parent'] or b in runs:
            row(link(t)+' − '+b,*(interval(d[k]) for k in ('S','W90','F','W','WS')))
section('相对 D0 的保护条件','以配对区间下限判定。F、W 至少 −1，WS 至少 −0.5，三项须同时满足。')
header('模型','ΔS','ΔF','ΔW','ΔWS','通过')
for t,a in data.items():
    row(link(t),*(interval(a['differences']['D0'][k]) for k in ('S','F','W','WS')),'是' if a['guards']['D0'] else '否')
section('同池机会与损失','得分和退分以同一父模型为参照，按场景键拆分正负变化后分别取平均。新增与丢失 90 只看 S 阈值，未附加 W。低分可救为存在 90 分解却交付低于 60 分时的平均损失，其余场景记零。门控净损失为相对全池最高分轨迹的门控损失差。最后两列为落后最优不超过 1、3 分的比例。')
header('模型','regret','得分','退分','新增 90','丢失 90','低分可救','门控净损失','1 分内','3 分内')
for t,d in diag.items():
    row(link(t,'pool'),*vals(d['levels'][t],'regret gained given_back new90 lost90 rescue_below60 net_gate_loss within1 within3'))
section('类内与跨类选择','leaders 强制每类保留父模型的一个赢家，沿用 free 的权重。末两列将 free 相对父模型的变化按两种替换顺序平均。leaders 对父模型的类内变化另行逐项校验为零。')
header('模型','free','leaders','free − leaders','leaders − 父模型','跨类变化','类内变化')
for t,d in diag.items():
    b=d['parent']
    row(link(t,'pool'),fmt(d['levels'][t]['S'][0]),fmt(d['levels'][t+'.leaders']['S'][0]),
        interval(d['differences'][t+'_minus_'+t+'.leaders']['S']),
        interval(d['differences'][t+'.leaders_minus_'+b]['S']),
        *vals(d['switch'][t+'_minus_'+b],'class_change within_change'))
section('距 93 分还差在哪里','按三种子等权平均，父模型只计一次。门控、进度、TTC、舒适为相对同池最高 S 的分项净损失，四项之和等于 regret。最后三列按是否存在和是否选到 90 分解划分相同的 regret。两套分解不能相加。')
header('策略','S','距离 93','regret','门控','进度','TTC','舒适','有 90 却漏选','无 90','已达 90')
sets={'Dense4096':[diag['D_flat']['levels']['Dense4096']]}
for arm in ('flat','pair','intent'):
    sets[arm]=[diag[t]['levels'][t] for t in runs if t.startswith('D') and t.endswith('_'+arm)]
for name,levels in sets.items():
    d={k:sum(r[k][0] for r in levels)/len(levels) for k in levels[0]}
    assert abs(d['S']-seeds['levels'][name]['S'][0])<2e-5
    assert abs(d['regret']-sum(d[k] for k in ('missed90_loss','no90_loss','already90_loss')))<2e-5
    row(name,fmt(d['S']),fmt(93-d['S']),*(fmt(d[k]) for k in ('regret','net_gate_loss','net_progress_loss','net_ttc_loss','net_comfort_loss','missed90_loss','no90_loss','already90_loss')))
section('更换赢家的代价','先按每个场景键求与父模型交付的差，再把增益与代价分开统计。换类与同类换轨互斥。保留和丢失以 S ≥ 90 为准。最后两列单独要求满足 W。')
header('策略','换类 %','同类换轨 %','得分','退分','原有 90 留住 %','丢失 90 %','新增 90 %','丢失 W90 %','新增 W90 %')
for name in ('flat','pair','intent'):
    row(name,*vals(seeds['levels'][name],'cross_class swap_inside gained given_back kept90 lost90 new90 lostW90 newW90'))
section('请求选中与执行分布','各列均为百分比。D 三组取三个种子均值，供给及全池执行混淆参照[路由诊断](ROUTING.md)。')
header('模型与口径','停慢','巡航','加速','减速','左变道','左转','右变道','右转')
for name in ('Dense4096','flat','pair','intent'):
    for k,label in [('pick','选中'),('exec','执行')]:
        row(name+' '+label,*(fmt(seeds['levels'][name][k+str(i)][0]) for i in range(8)))
section('训练和现场用时','训练秒数含进程初始化、读数据与四次内验证。显存为单进程框架统计的峰值。现场为每个场景键从绑定缓存到完成 16 条生成与选择的同步计时，包含设备并发竞争，不含回放和视觉编码。')
header('模型','选中步','内验证 S','训练秒','分配 GiB','保留 GiB','现场 p50 秒','现场 p95 秒')
for t,r in runs.items():
    timing=r['timing']
    b=read(t+'/fit.json')['best']
    row(link(t,'fit'),b['step'],fmt(b['S']),fmt(timing['seconds']),
        *(fmt(timing['peak_'+k]/2**30) for k in ('allocated','reserved')),
        *(fmt(x) for x in data[t]['seconds_p50_p95']))
(root/'TABLES.md').write_text('\n'.join(out)+'\n')
