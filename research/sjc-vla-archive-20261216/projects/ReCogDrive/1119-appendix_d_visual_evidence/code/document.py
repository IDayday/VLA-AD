"""Assemble appendix D and a self-contained Chinese HTML report from verified examples."""
import base64,json,html,shutil
from pathlib import Path
from select_cases import TASK,W,LABELS,load_router_ranks
RANKS=load_router_ranks()
data=json.loads((TASK/'cases.json').read_text());events=json.loads((TASK/'events.json').read_text())
repo=W/'1113-overleaf-paper/repo';out=W/'doc/work-output'/TASK.name;out.mkdir(exist_ok=True,parents=True)
plates=TASK/'plates'
def asset(stem,caption):
    p=repo/'figures/qualitative_routing';p.mkdir(exist_ok=True)
    shutil.copyfile(plates/(stem+'.pdf'),p/(stem+'.pdf'))
    return (r'\noindent\begin{minipage}{\textwidth}\centering'+'\n'+r'\includegraphics[width=\linewidth]{figures/qualitative_routing/'+stem+'}\n'+r'\captionsetup{hypcap=false}\captionof{figure}{'+caption+r'}\label{fig:d_'+stem+'}\n'+r'\end{minipage}\par'+'\n')

tex=[r'''\onecolumn
\section{Qualitative Analysis of Routed Repairs}
\label{sec:qualitative_routing}
\subsection{Which repair does the router select?}
We show one held-out NAVSIM v2 scene for each of the 32 operators in the ReCogDrive-IL bank. In each scene RPR selected the displayed repair from all 33 candidates. It attains the highest scene ePDMS on the displayed stream and on the five-stream mean, holding adjacent choices at their deployed values. Fourteen of the 32 five-stream maxima are unique. These examples were selected for improvement over Base and illustrate the bank's behavior.

Each row pairs the front-camera observation with a bird's-eye view of four full action-head plans under the same action noise. Forward points right and ego-left points up. End markers identify the selected repair (teal circle), Base (red square), and two lower-scoring alternatives (purple triangle and orange diamond). The right plot resolves overlapping paths by showing their displacement from Base over time. Panel captions report the router rank among all 33 candidates (1/33 is best) and the measured ePDMS of the displayed rollout. The tie count refers to the five-stream mean. RPR makes one choice per scene across the five streams.
''']
# Each quartet receives a specific observation drawn from its displayed panels.
for i in range(8):
    rows=data['bank'][i*4:i*4+4];stem=f'bank_{i+1:02d}'
    if i:tex.append(r'\clearpage'+'\n')
    ids=[r['operator'] for r in rows];rep=max(rows,key=lambda r:r['min_sep'])
    a,b,*_=rep['slots']; x,y=rep['dxy'][0];tags=rep['tags']
    axis=1 if tags[0] in ['Farther left','Farther right'] else 0
    offset=rep['dxy'][0][axis]
    direction=('to the left of' if offset>0 else 'to the right of') if axis else ('ahead of' if offset>0 else 'behind')
    sentence=(f'In the O{a:02d} scene the selected plan ends {abs(offset):.1f} m {direction} Base at 4 s. '
              f'Its displayed ePDMS increases from {rep["score"][1]:.1f} to {rep["score"][0]:.1f}.')
    tex.append(asset(stem,r'\textbf{Routed repairs, O'+f'{ids[0]:02d}--O{ids[-1]:02d}.'+'} '+sentence))
tex.extend([r'''\clearpage
\subsection{A shared operator across driving sessions}
Each row shows one operator selected in three scenes from different driving sessions. O13 shortens the forward displacement, and O20 and O22 extend it. O15 and O10 shift the endpoint left and O31 shifts it right. Within each row the direction recurs despite changes in road geometry and the original plan. The displacement magnitudes vary with the scene.
''',asset('cross_scene',r'''\textbf{Cross-scene reuse.} All 18 selected repairs attain the maximum five-stream mean ePDMS among the 33 candidates. Dashed red paths and squares show Base, and teal paths and circles show the repair. Labels give Base and repaired ePDMS on the displayed stream and the change in forward or left displacement at 4\,s.''')])
tex.extend([r'''\clearpage
\subsection{When the router keeps the original plan}
''',asset('identity',r'''\textbf{Identity selections.} RPR ranks Base first in both scenes. Base achieves 100 ePDMS and shares the best five-stream mean with other candidates. In the first scene both displayed repairs score 87.5. In the second, the alternatives score 87.3 and 95.5. Each panel reports the router rank and measured ePDMS for all three plans.'''),
r'''\subsection{What changes at the first failure?}
''',asset('critical_events',r'''\textbf{The six repairs in Fig.~\ref{fig:operator_repair_cases} at the first Base failure.} Footprints mark Base (dashed red) and repair (teal) at the same instant in 10\,Hz simulation. Amber marks the actor contacted by Base. A and C shift into the bend and retain road compliance. B gains 0.96\,m of route progress over the rollout. D approaches the lead vehicle more slowly, and E nearly stops for the crossing bus. Speeds use the preceding 0.5\,s. In F, O28 passes 0.93\,m farther right at the time of Base contact. The repaired rollouts retain both road compliance and the no-at-fault collision score.''')])
sec=repo/'sec/appendix_qualitative_routing.tex';sec.write_text('\n'.join(tex))
main=repo/'CVPR 2027.tex';s=main.read_text();anchor=r'\input{sec/appendix_hyperparameters}';add=r'\input{sec/appendix_qualitative_routing}'
if add not in s:
    assert s.count(anchor)==1;main.write_text(s.replace(anchor,anchor+'\n'+add))
experiments=repo/'sec/4_experiments.tex';s=experiments.read_text()
old=r'Appendix~\ref{sec:appendix_additional_experiments} provides further case analysis.'
new=r'Appendix~\ref{sec:appendix_additional_experiments} gives case-level metrics, and Appendix~\ref{sec:qualitative_routing} visualizes routing decisions and the trajectories at the first failure.'
if new not in s:
    assert s.count(old)==1;experiments.write_text(s.replace(old,new))

def image(stem):
    encoded=base64.b64encode((plates/(stem+'.png')).read_bytes()).decode()
    return f'<img loading="lazy" src="data:image/png;base64,{encoded}" alt="{stem} 轨迹对照图">'
def table(columns,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+c+'</th>' for c in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
zh=dict(zip(LABELS,['前向位移增加','前向位移缩短','终点向左移','终点向右移']));zh['Original']='原轨迹'
def detail(row):
    def label(k):return f'O{k:02d}' if k else 'Base'
    return (f'<details><summary>{label(row["operator"])} · {row["token"]} · 五流最高分候选数 {row["ties"]}/33</summary>'
            +f'<p>驾驶会话 {row["session"]}，TEST 行 {row["test_row"]}，缓存索引 {row["index"]}，S{row["noise"]}。展示流有 {row["stream_ties"]} 个候选并列或单独第一。</p>'
            +table(['候选','本场景相对 Base 的变化','路由预测排名','本流 ePDMS','五流均值','4 s 前向差 / m','4 s 左向差 / m'],[
                    [label(k),zh[t],f'{RANKS[row["token"]][k]}/33',f'{z:.3f}',f'{v:.3f}',f'{xy[0]:+.2f}',f'{xy[1]:+.2f}'] for k,t,z,v,xy in zip(row['slots'],row['tags'],row['score'],row['mean_score'],row['dxy'])])+'</details>')
parts=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实场景中的表征修复与路由选择</title><style>body{max-width:1040px;margin:auto;padding:32px 20px 60px;color:#1b2934;font:16px/1.65 system-ui,sans-serif}p{max-width:86ch}h2{margin-top:2em;border-bottom:1px solid #c6d4d8}img{display:block;width:100%;height:auto;margin:14px 0}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:.45em;border-bottom:1px solid #ddd;text-align:center}details{margin:7px 0}summary{cursor:pointer;color:#17545d}.scroll{overflow:auto}nav a{margin-right:1em;color:#17545d}section{scroll-margin-top:16px}</style><h1>真实场景中的表征修复与路由选择</h1><nav><a href="#bank">32 个算子</a><a href="#cross">跨场景复用</a><a href="#base">保留 Base</a><a href="#event">关键时刻</a><a href="#audit">选例与复核</a></nav>
<p>在正式 ReCogDrive-IL/v2 的 12,146 个 TEST 场景中，32 个修复算子各有至少一个被部署路由选中、相对 Base 明显提分、且在 33 个候选中实测最高的场景。下列 32 例的五噪声均值增益为 60.0 至 100.0 分。14 例独占五流最高分，18 例并列最高。这是按效果挑选的定性案例，不能由此估计全体样本的成功率。</p>
<section id="bank"><h2>同一场景中，四种候选会怎样行驶？</h2><p>照片为对应时刻的前视相机。BEV 横向指向车辆前方，图面向上为自车左侧；灰块为当前观测到的参与者。青色实线圆点是选中修复，红虚线方块是原轨迹，紫色点划线三角和橙色点线菱形是两个不同修复方向的较差候选。末端符号表示 4 秒位置。右图按同一时间对齐，沿差异更易分辨的一个坐标绘制相对 Base 的位移，不移动实际轨迹。</p><p>每条轨迹的图下注给出 <b>Router rank</b>（路由器根据预览和场景对全部 33 个候选给出的排名，1/33 为第一名）和 <b>ePDMS</b>（原动作头完整计划在所示噪声流的实测分数，0–100）。五条噪声流共用一个路由选择，S0–S4 表示画出的实际样本，图首的并列数按五流均分计算。方向文字描述该场景 4 秒终点相对 Base 的变化。精确分数及五流均值可展开查看。</p>''']
for i in range(8):
    rows=data['bank'][4*i:4*i+4];parts.append(f'<h3>O{4*i+1:02d}–O{4*i+4:02d}</h3>'+image(f'bank_{i+1:02d}')+''.join(detail(x) for x in rows))
parts+=['</section><section id="cross"><h2>同一算子在三个驾驶会话中的共同变化</h2><p>6 行分别固定一个算子，每行 3 个场景来自不同会话，均为实际选中且达到最高分的修复。O13 缩短前向位移，O20、O22 增加前向位移，O15、O10 左移，O31 右移。图下给出对应样本的 Base → 修复分数及关键方向的位移差。这些是实例中的共同变化，同一算子在其他场景可以产生不同效果。</p>'+image('cross_scene')]
for group in data['cross']:
    parts.append('<details><summary>O%02d · %s · 三个场景</summary>'%(group[0]['operator'],zh[group[0]['tags'][0]])+''.join(detail(x) for x in group)+'</details>')
parts+=['</section><section id="base"><h2>原轨迹已经足够好时</h2><p>这两次路由实际选择了恒等候选。两条 Base 在所示样本中均为 100 分，也并列五流最优。第一例的两条修复均降至 87.5 分。第二例的两条修复分别降至 87.3 分和 95.5 分。</p>'+image('identity')+''.join(detail(x) for x in data['identity'])+'</section>',
'<section id="event"><h2>六个原图案例在首次失败时发生了什么？</h2><p>这里沿用 V2.1 中 A–F 的 token、算子和噪声。图为 10 Hz 仿真轨迹的事件局部放大；车框和后轴点位于 Base 首次碰撞或越出可行驶区域的同一时刻，橙色轮廓为 Base 此时接触的交通参与者。速度取事件前 0.5 秒的位移除以时长，进度为整个轨迹的路线进度。六条修复轨迹在回放中都通过道路合规和无过失碰撞检查。</p>'+image('critical_events')]
descs=['左弯首次越界时，修复后后轴比 Base 更靠左 0.74 m。','起步路段首次越界时，修复后沿自车前向多走 0.89 m，整段路线进度增加 0.96 m。','右弯首次越界时，修复后的后轴较 Base 向右 0.23 m。','在 Base 接触前车前的半秒内，修复轨迹的自车平均速度从 1.19 降到 0.92 m/s，事件时少向前走 0.77 m。','横穿公交车出现在原轨迹前方，修复轨迹在事件前半秒仅以约 0.01 m/s 移动，Base 为 0.89 m/s。','两条轨迹在事件前的速度接近，修复轨迹在 Base 接触时向右偏移 0.93 m。']
parts.append(table(['案例','算子','噪声','时刻 / s','Base → 修复','变化'],[[e['code'],f'O{e["operator"]:02d}',f'S{e["noise"]}',f'{e["event"]:.1f}',f'{e["scores"][0]:.0f} → {e["scores"][1]:.2f}',t] for e,t in zip(events,descs)]))
parts.append('''</section><section id="audit"><h2>选例与复核</h2><details><summary>最佳候选、分数比较和样本选择</summary><p>按正式 epoch 4 TEST 结果中全部 33 个候选的未舍入路由分数降序排名，并核对实际选中的候选均排名第一。主图的 32 例、18 个跨场景例和 2 个保留 Base 例均按候选逐一核对。固定相邻场景为已部署的选择，重新组成每个候选的当前场景 ePDMS，并检查替换对后续相邻规划一致性分数的影响；同时用固定 Base 邻居的当前分数和单点替换收益交叉检验。被选候选在这四种比较下，在五流均值与展示流上均达到 33 个候选的最大值（容差 10⁻⁸ 分）。这是固定邻居时的候选比较。图中的 Base 是在同一邻居条件下以恒等候选重算。</p><p>对 32 个算子，要求五流均值和展示样本相对 Base 至少提升 10 分。代表性参考 TRAIN 全场景和五流的平均终点变化方向，在符合条件的 TEST 例中综合考虑方向一致性、提分和轨迹分离度。两个对照的展示分数及五流均值均低于选中项，4 秒终点主变化方向分别按前向、后向、左移、右移划分（前向位移按 2 m、横向按 1 m 做尺度比较）。每对展示轨迹至少有一个同步航点相距 0.35 m。跨场景按同一主变化方向与不同会话成组，六个事件案例单独沿用原图的官方回放分数与首个失败时间。</p></details>''')
parts.append('<details><summary>归档与来源</summary><p>表征修复主配置 K=32、r=48、λ=1。数值来自正式 TEST 输出和逐候选五流反馈；地图几何与自车原点取该帧的 v2 metric cache。原图六例使用此前的逐场景 10 Hz 仿真记录。研究任务目录 <code>'+str(TASK)+'</code> 存有选例清单、全部候选复核记录及生成脚本。</p><p><code>'+html.escape(data['test_result']['path'])+'</code></p><p><code>'+html.escape(data['feedback']['path'])+'</code></p></details></section></html>')
# Align the longer scene-change column as a unit.
parts[0]=parts[0].replace('</style>','#event td:last-child,#event th:last-child{text-align:left}</style>')
(out/'qualitative_routing.html').write_text('\n'.join(parts))

