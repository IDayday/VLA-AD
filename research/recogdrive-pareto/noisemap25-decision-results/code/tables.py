"""Render archived aggregate diagnostics and, when available, matched inner comparisons."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((root/(name+'.json')).read_text())
u,c=read('union'),read('components')
lines=[]
def para(s):
    lines.extend([s,''])
def row(*args):
    lines.append('| '+' | '.join(map(str,args))+' |')
def table(*titles):
    row(*titles)
    row('---',*(['---:']*(len(titles)-1)))
def number(v):
    return ('%.2f'%v).replace('-','−') if abs(v)>=.005 else '0.00'
def ci(a):
    return number(a[0])+' ['+number(a[1])+', '+number(a[2])+']'
def fields(d,keys):
    return [number(d[k][0]) for k in keys.split()]
def section(title,note):
    para('\n## '+title)
    para(note)
def emit(file):
    (root/file).write_text('\n'.join(lines).rstrip()+'\n')
    lines.clear()
para('# 冻结候选的事后诊断')
para('原开发面板 256 帧，双键 91、137 在帧内平均，按 13 条日志等权。对日志配对重抽 10,000 次，区间为 95% 百分位区间。比例乘 100，分数为百分制。以下使用真值选轨的行只用于估计机会和归因。')
section('已有赢家能互相补多少','每个种子取父模型和三个旧校正器各自的赢家，再按回放真值取最高。最后一行用三个种子的全部赢家加同一父模型。槽位为不同索引数，重叠为各模型正向收益之和减去并集收益。一致损失仅累计所有模型选中同一槽位时的差距。')
table('范围','并集 S','追回','剩余差距','正增益之和','重叠','不同槽位','一致率 %','一致损失','仅修严重上限','只修其余上限')
for k,v in [*u['per_seed'].items(),('三种子平均',u['mean_seed']),('全部十份',u['all9_plus_parent'])]:
    row(k,ci(v['union_S']),*fields(v,'recovered uncovered sum_individual_gains overlap distinct_slots distinct_1_rate unanimous_loss'),
        ci(v['only_rescue_ceiling']),ci(v['except_rescue_ceiling']))
section('以父模型为准的固定分组','严重为有 90 分解但交付低于 60，中等为有 90 分解但交付在 [60,90)，其余包含无 90 分解和原本已交付 90 分解的情形。三组均以全体为分母，分组净贡献相加等于总体变化。')
table('旧模型','严重 ΔS','中等 ΔS','其余 ΔS','合计 ΔS','严重升至 90 %','新增严重 %')
for k,v in u['fixed_parent_groups'].items():
    row(k,*(ci(v[t]) for t in ('severe','mid','rest','delta')),*fields(v,'rescued90 new_collapse'))
section('全池五分量真值替换','每次只替换指定分量，再按原公式重排 16 条，回放真值计算选中项表现。得分和退分均相对原父模型分开取正负部分的绝对值。NC 为无责任碰撞项，DAC 为可行驶区域，EP 为进度，TTC 为碰撞时间，Comfort 为舒适度。')
table('替换','S','ΔS','F %','W90 %','换轨 %','得分','退分','严重组贡献')
for k,v in c['subsets'].items():
    row(k,number(v['S'][0]),ci(v['delta_S']),*fields(v,'F W90 switched gain harm delta_rescue'))
section('平均边际贡献','Shapley 对每个分量在全部加入次序中的边际变化取平均。相关分量共享信息，贡献不能解释为单独改善该预测头的因果收益。')
table('分量','Shapley ΔS','单独替换 ΔS')
for k,v in c['shapley_S'].items():
    row(k,ci(v),ci(c['subsets'][k]['delta_S']))
section('预测前两名的分差','大错为相对池内最优损失至少 30 分。损失均以所有场景键为分母，各档之间可相加。')
table('分差','占比 %','损失','大错比例 %','大错损失','严重组损失')
m=c['metrics']
for k,title in [('lt1','小于 1'),('1to5','[1,5)'),('ge5','至少 5')]:
    row(title,*(ci(m['margin_'+k+'_'+t]) for t in ('rate','loss','large_rate','large_loss','rescue_loss')))
section('严重组内所有好解都被低估','好解指 S ≥ 90。每行要求所有好解的 Q 均低于给定阈值，阈值嵌套，行间不能相加。第三、四列为加权均值之比。')
table('阈值','全体比例 %','占严重组 %','占严重损失 %','全体损失贡献')
for k in (60,80,90):
    r,l=[m['rescue_all_high_Qlt%d_'%k+t] for t in ('rate','loss')]
    row(k,ci(r),number(100*r[0]/m['avoidable_low'][0]),number(100*l[0]/m['rescue_below60'][0]),ci(l))
if (root/'ep-split.json').exists():
    section('进度替换时的安全检查','比较原赢家和替换 EP 后的新赢家。通过要求 NC、DAC、TTC 均至少 0.999999。比例和分数变化的分母为全体。两条均通过时门控和 TTC 固定，可将进度排序与安全状态改变分开。')
    table('安全检查','占比 %','换轨 %','ΔS','得分','退分','ΔEP')
    labels=dict(both_pass='均通过',new_only='仅新赢家通过',old_only='仅原赢家通过',neither='均未通过')
    for k,v in read('ep-split')['unconditional_log_weighted_points'].items():
        row(labels[k],*fields(v,'share switched'),ci(v['delta']),*fields(v,'gain harm EP_change'))
emit('DIAGNOSTICS.md')
for stage in ('inner-pilot','inner-full'):
    if not (root/(stage+'.json')).is_file():
        continue
    doc=read(stage)
    para('# 内验证结果')
    para('1,646 帧、%d 条日志，三个固定轮换在帧内取均值。评分器种子为 %s。训练选点与下表复用内验证集，不能当成独立确认。分数用百分制，比例乘 100。'%(
        doc['logs'],'、'.join(doc['per_seed'])))
    section('按锁定权重交付','本表保留模型原始分数，不用回退值替代。两者取优仅允许事后在本臂和 Dense4096 交付中选一个。右两列显示相对父模型的净变化和两者取优上限相对旧 flat 的变化。')
    table('模型','S','W90 %','F %','W %','WS','两者取优','ΔS','Δ取优上限')
    lv=doc['levels']
    for k,v in lv.items():
        row(k,ci(v['S']),*fields(v,'W90 F W WS joint_oracle'),
            '—' if k=='Dense4096' else ci(doc['paired'][k+'_minus_base']['S']),
            number(v['joint_oracle'][0]-lv['flat']['joint_oracle'][0]))
    section('换轨得失','基于未换轨的父模型划定严重、中等、其余三组。新增严重指池内有 90 分解，父模型交付至少 60 而新赢家低于 60。换请求率以全体为分母。')
    table('模型','换轨 %','换请求 %','得分','退分','严重 ΔS','中等 ΔS','其余 ΔS','新增严重 %','大错损失','预测偏差')
    for k,v in lv.items():
        row(k,*fields(v,'changed changed_request gained given_back rescue_delta mid_delta rest_delta new_collapse large_loss bias'))
    section('相对满分的损失','四项之和等于 100 − S。这里的损失包含候选供给限制，不能与相对池内最佳的净损失直接比较。')
    table('模型','门控','TTC','进度','舒适度','相对池内最优损失')
    for k,v in lv.items():
        row(k,*fields(v,'gate_loss ttc_loss progress_loss comfort_loss regret'))
    section('配对差与交互项','主比较为 both 减 Dense4096。交互项为 (both − direct) − (utility − flat)。右侧列出每个种子的 S 差。')
    table('比较','ΔS','ΔF','ΔW','ΔWS','ΔW90',*doc['per_seed'])
    for k,v in doc['paired'].items():
        def diff(b):
            if k=='interaction':
                return b['both']['S'][0]-b['direct']['S'][0]-b['utility']['S'][0]+b['flat']['S'][0]
            a,t=k.split('_minus_')
            return b[a]['S'][0]-b['Dense4096' if t=='base' else t]['S'][0]
        row(k.replace('_minus_',' − '),*(ci(v[j]) for j in ['S','F','W','WS','W90']),
            *(number(diff(b)) for b in doc['per_seed'].values()))
    for seed,block in doc['per_seed'].items():
        section('种子 '+seed,'均为本次内验证上的点估计。')
        table('模型','选中步','S','W90 %','F %','W %','WS','换轨 %','得分','退分','两者取优','新增严重 %')
        for k,v in block.items():
            label=('D'+('' if seed=='19' else seed)+'_flat') if k=='flat' else 'J'+seed+'_'+k
            row(k,doc['locked'].get(label,{}).get('step','—'),*fields(v,'S W90 F W WS changed gained given_back joint_oracle new_collapse'))
    emit(stage.upper()+'.md')
