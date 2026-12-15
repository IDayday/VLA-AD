"""Publish the diagnostic that separates earlier-action uncertainty from actual driving gains."""
from pathlib import Path
from residual_panel import ROOT,read
p=ROOT.parent/'doc/work-output/1202-vla-action-head/index.html'
ref='../../../1202-vla-action-head/'
def link(f,name):return f'<a href="{ref}{f}">{name}</a>'
h=read(ROOT/'evidence/hidden-plan-v1/hold.json')
n=read(ROOT/'evidence/nontrivial-memory-v1.json')
s=n['results']['0.005']['three_resolve_and_change_action']
case=read(ROOT/'results/figures/previous-plan-case.json')
text=f'''<section id="memory-scope"><h2>哪些过去的动作会改变现在的选轨？</h2>
<figure><img src="{ref}results/figures/previous-plan-case.png" alt="真实训练场景前视图、两条候选和先前计划的运动曲线"><figcaption>从固定的128个TRAIN请求中，按跟踪轨迹平均分离距离取中位示例。两个备选的原始视觉分只差0.00046。橙色方案的加速度幅值变化率相对前计划超出阈值，绿色方案在阈值以内。{link('results/figures/previous-plan-case.json','样本和选择规则')}</figcaption></figure>
<p>给定窗口内历史时刻的真实候选分，2,103 个具备三条相邻边的训练域留出窗口中，有 {s['n']} 个（{100*s['frequency']['mean']:.2f}%）在只看一次转移时不能保证输出唯一，三次后所有入口动作都导向同一个、且与无历史基点不同的命令。这组窗口中，三步重放相对无历史的 ePDMS 高 {100*s['metrics']['replay_minus_base_v2']['mean']:.2f} 分，相对从最近一步最高分开始的实际重放高 {100*s['metrics']['three_minus_one_v2']['mean']:.2f} 分。分组由动作及舒适度定义，其中包含预期的舒适度增益，证据不能直接扩展到道路安全。真实官方输入的逐帧“快照”模型另行验证重复菜单及完整相邻物理矩阵。{link('evidence/nontrivial-memory-v1.json','各类窗口的分量、区间和样本数')} · {link('notes/standard-four-frame.md','独立请求协议')}</p>
<p>让只读当前前视图和四个自车状态的学生预测上一命令对当前各候选的影响。按学生自身上一步实际发出的命令学习，在独立留出相对无历史基点高0.356分；对验证选出的最强固定软前策略只有+0.009分（95%区间−0.086至+0.096）。预订的0.25分创新门槛未达。{link('evidence/hidden-plan-v1/hold.json','学生实际连帧结果')} · {link('notes/hidden-plan-distillation-audit.md','相关工作与失败解释')} · {link('paper/replanning/build/main.pdf','关于规划记忆的英文工作稿及附录')}</p>
<p>{link('results/benchmark-scoreboard/navsim.csv','已开封的正式NAVSIM分数表')} 保留每个可部署模型的信息条件和用户阈值。原始传感器窗、官方单请求及跨调用持久状态各有独立来源回执。</p></section>'''
html=p.read_text();start=html.find('<section id="memory-scope">');following=html.find('<section id="replanning">')
if start>=0:html=html[:start]+html[following:]
html=html.replace('<section id="replanning">',text+'\n<section id="replanning">',1)
if 'href="#memory-scope"' not in html:html=html.replace('<a href="#replanning">','<a href="#memory-scope">历史如何影响此刻动作</a><a href="#replanning">',1)
p.write_text(html)
