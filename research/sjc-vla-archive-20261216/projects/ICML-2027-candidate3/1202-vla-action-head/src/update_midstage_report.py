"""Replace the midstage evidence section in the Chinese task report from accepted result files."""
from pathlib import Path
import json

T=Path(__file__).resolve().parents[1]
dest=T.parent/'doc/work-output/1202-vla-action-head/index.html'
ref='../../../1202-vla-action-head/'
def get(name):return json.loads((T/name).read_bytes())
def link(name,title):return f'<a href="{ref}{name}">{title}</a>'
def value(x):return f'{100*x:.2f}'
def interval(x):return f'{100*x[0]:+.2f} 至 {100*x[1]:+.2f}'
hold=get('evidence/policy-credit-v1/hold.json');q=hold['paired']['joint__incoming2']['v2']
pixel=get('results/local-pixel-dev-v1.json')['primary_mean_v1_v2']
tem=get('results/temporal-camera-dev-v1.json')['results']['v2.2']['world__global']['score']
hard=get('results/cotrain-formal-20k-v1/NAVHARD/summary.json')['version_results']['v2.2']['group_scores']
hf=get('evidence/history-sync-screen-v1.json')['results']['0.005']['3']['hold']
chains={}
for v in ['v1.1','v2.2']:
    z=get('evidence/chainflow-85k/paired-spatial-confirmation-'+v+'.json')['strata']['held_out_from_author_action_training']
    chains[v]=z['chainflow_minus_control']['score']
e=get('evidence/credit_inertia/TUNE-dev-selection.json')
names=['base',e['selected']['history-ctra']['constrained_policy'],e['selected']['history-previous-vla']['constrained_policy'],e['selected']['online-memory']['constrained_policy']]
body=''.join('<tr><td>'+label+'</td>'+''.join('<td>'+value(e['scores'][n]['all'][k])+'</td>' for k in ('pdms','epdms','noec'))+'</tr>'
             for n,label in zip(names,['空间基点','四帧估计匀加速度与转率','四帧重建上一条 VLA 计划','保存上一条实际发出计划'],strict=True))
section=f'''<section id="replanning"><h2>下一次重规划需要知道上一条什么信息？</h2>
<p>两条分别看起来可行的命令可能要求车辆在相邻时刻突然改变运动。我们对 22,528 条原始 TRAIN 观测的各 64 个真实备选进行原生模拟，取得 18,642 个相邻时刻的 76,357,632 次候选配对结果。26 万余次直接调用双帧舒适度函数的核对均一致。</p>
<p>在 22 个录制、4,096 个留出时刻，给当前与前一时刻同时分配决策回报，相对冻结空间基点提高 {value(hold['paired']['joint__base']['v2']['difference'])} 分 ePDMS。相对用同等梯度尺度的最强单端对照，差为 {value(q['difference'])} 分，录制簇 95% 区间 {interval(q['ci95'])}。低于事前要求的 0.25 分。同一批权重在六个新开发录制上，三种子融合的空间基点、双端学习和随机单配对分别得到 89.76、89.82 和 90.13。{link('notes/policy-credit-contract.md','事前判断规则')} · {link('evidence/policy-credit-v1/hold.json','训练域留出')} · {link('results/policy-credit-real-v1/TUNE-dev/summary.json','真实开发')}</p>
<p>沿用 World4Scorer 的历史计划约束，在相同空间菜单上只调整历史加权。各行在开发上选择保持 PDMS 和不含两帧舒适度的得分各至多下降 0.10 分的最高 ePDMS 点。使用每次请求自带的四帧和保存跨请求记忆是两种不同信息条件。下表均为开发成绩。</p>
<div class="flow"><table><thead><tr><th>可用的历史</th><th>PDMS</th><th>单阶段 ePDMS</th><th>去除跨帧项的 v2 分</th></tr></thead><tbody>{body}</tbody></table></div>
<p>{link('evidence/credit_inertia/TUNE-dev-selection.json','逐权重原生结果')} · {link('evidence/credit_inertia/formal-rule.json','正式选择规则')} · {link('notes/credit-with-history-contract.md','同预算的学习读出与历史比较')}</p>
<details><summary>何时能从四帧重建更早的规划状态？</summary><p>先给算法窗口中每一帧的真实候选分，检查无论早先从哪条候选进入，三次重规划后是否收敛到唯一命令。训练域留出 {hf['endpoints']:,} 个具备三条相邻边的窗口，权重 0.005 时，{value(hf['metrics']['exact_all_starts']['mean'])}% 的窗口对全部 64 个入口状态给出同一个终点。只取起点最高分候选再推进三次，已与该片段线上策略匹配 {value(hf['metrics']['single_seed_equals_online']['mean'])}%。旧模型历史帧的完整输入不总能由当前四帧取得，尚需区分给定历史发射后的数学结果和实际独立请求的性能。{link('evidence/history-sync-screen-v1.json','完整权重、窗口长度及区间')} · {link('notes/finite-history-screen.md','止损规则')}</p></details></section>
<section id="strong-controls"><h2>数据增强、图像读取与公开强对照</h2><p>2 万条真实训练输入、四个训练种子下，在 225 个官方 NavHard 两阶段组中，同曝光额外真实、仅模仿合成老师、仅合成原生分、两项合用的独立 1,024 词表集成分别为 {value(hard['extra_real-ensemble'])}、{value(hard['synthetic_imitation-ensemble'])}、{value(hard['synthetic_native-ensemble'])} 和 {value(hard['synthetic_both-ensemble'])}。两项合用相对额外真实的增益 2.63 分，95% 区间 −0.53 至 +5.49。发布扰动留出上的 10.49 分增益没有等量转化到独立官方双阶段任务。{link('results/cotrain-formal-20k-v1/NAVHARD/summary.json','完整四训练种子与单条融合')} · {link('notes/spatial-synthetic-fit.md','更强空间头的训练对照')}</p>
<p>开发上，保持空间坐标编码与可见性，将真实局部图像换成同场景平均特征，跟踪投影相对命令投影的优势在两版评分平均缩小 {value(pixel['value'])} 分，95% 区间 {interval(pixel['ci95'])}。共用可见性或平移真实画面时结论较弱。加入前一张真实图像，世界坐标对齐相对共享全图的 ePDMS 差 {value(tem['difference'])} 分，95% 区间 {interval(tem['ci95'])}。{link('results/local-pixel-dev-v1.json','72 个图像内容与坐标对照')} · {link('results/temporal-camera-dev-v1.json','双图开发验证')}</p>
<p>复现已发布的 ChainFlow-VLA 85k 权重，并剔除与其动作训练名单重叠的源录制。共同确认面板含 3,241 个场景、11 个录制，ChainFlow 获得 {value(chains['v1.1']['chainflow'])} PDMS、{value(chains['v2.2']['chainflow'])} ePDMS，同一批场景的空间执行集成为 {value(chains['v1.1']['control'])} 和 {value(chains['v2.2']['control'])}。两种模型分别更擅长不同评价，传感器和动作生成方式也不同。{link('notes/chainflow-85k.md','本地权重、推理与划分')} · {link('evidence/chainflow-85k/paired-spatial-confirmation-v1.1.json','共同确认 PDMS')} · {link('evidence/chainflow-85k/paired-spatial-confirmation-v2.2.json','共同确认 ePDMS')}</p>
<p>{link('paper/build/main.pdf','英文工作稿及附录')} 已排版，正式审稿尚待研究主张及实验稳定。</p></section>'''
doc=dest.read_text()
start=doc.find('<section id="replanning">');end=doc.find('<section id="status">')
if start>=0:doc=doc[:start]+doc[end:]
doc=doc.replace('<section id="status">',section+'\n<section id="status">',1)
if 'href="#replanning"' not in doc:doc=doc.replace('<a href="#status">','<a href="#replanning">连续重规划</a><a href="#strong-controls">训练与公开对照</a><a href="#status">',1)
dest.write_text(doc)
