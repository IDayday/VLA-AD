"""Refresh the Chinese report from opened standard-input, timing and paired-action receipts."""
from html import escape
from pathlib import Path
import re
from residual_panel import ROOT,read

dest=ROOT.parent/'doc/work-output/1202-vla-action-head/index.html'
rel='../../../1202-vla-action-head/'
def link(path,name):return '<a href="'+rel+path+'">'+escape(name)+'</a>'
def pts(x):return f'{100*x:.3f}'
def effect(x):
    return f"{100*x['difference']:+.2f} [{100*x['ci95'][0]:+.2f}, {100*x['ci95'][1]:+.2f}]"
def tab(headers,rows):
    return '<div class="flow"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'

html=dest.read_text()
parts=['<section id="standard-request"><h2>只给一次官方请求，能恢复多少驾驶分？</h2>']
rows=[];refs=[]
for scope,label in [('TUNE-dev','开发'),('TUNE-confirmation','独立确认'),('TEST','NAVTEST'),('NAVHARD','NavHard 双阶段')]:
    obs=f'cache/agentinput-inertia-v1/{scope}/observation/PASS.json'
    opened=f'evidence/agentinput-inertia-v1/opened-{scope}.json'
    if not (ROOT/obs).exists():continue
    observed=read(ROOT/obs);n=observed['rows'];source=ROOT/opened
    if not source.exists() and (ROOT/('results/independent-request-identity-v1/'+scope+'.json')).exists():
        opened='results/independent-request-identity-v1/'+scope+'.json';source=ROOT/opened
    if source.exists():
        s=read(source)['native']['v2.2']['score'];r=[label,f'{n:,}',pts(s['IL']),pts(s['arm']),effect(s)]
        refs.append(link(opened,label+'原生回执'))
    else:r=[label,f'{n:,}','待原生验收','待原生验收','—']
    rows.append(r)
parts+=['<p>每次调用只读当次四帧相机、局部二维位姿、速度、加速度、导航和标定。按固定 0.5 秒重建前一拍的 VLA 计划，在当前模型自己的 64 个候选中选择一条轨迹。下表使用 β=.005，所有训练权重和动作生成器在对比前冻结。</p>',
        tab(['总体','已验收输入','无记忆 ePDMS','四帧独立 ePDMS','提高点数 [95% 区间]'],rows),
        '<p>输入验收已覆盖 12,146 个 NAVTEST 场景和 5,912 个 NavHard 请求。与前期原始记录窗相比，两个目标集的当前候选与基础选择完全相同，上一条计划仍有差异。每个目标分别重新运行官方评分。</p>']
if refs:parts.append('<p>'+' · '.join(refs)+'</p>')
single=ROOT/'runs/standalone-agent-v1/TUNE-dev/PASS.json'
if single.exists():
    d=read(single)
    parts.append(f"<p>可直接调用的官方 AbstractAgent 固定每个动作头的矩阵批形，只读当次请求。独立逐次调用在 {d['observations']:,} 个开发场景中有 {d['different_vs_batched']} 条轨迹与原分片批处理不同。全部发生在尾部小批量；对差异请求改回原批形可逐条复现。完整目标对这个固定入口另外评分。"+link('deploy/README.md','运行入口与权重')+' · '+link('evidence/standalone-width-audit.json','批形复核')+'</p>')

for split,label in [('TEST','NAVTEST'),('NAVHARD','NavHard 双阶段')]:
    f=f'results/metric-first-history-v1/{split}/summary.json'
    if not (ROOT/f).is_file():continue
    v=read(ROOT/f)['results'];x=v['v2.2']['individual_scores']
    parts.append('<h3>'+label+' 上两种开发选参规则</h3>'+
        tab(['策略','兼顾 PDMS 与去 EC 的工作点','只最大化开发 ePDMS 的工作点'],[
        ['一次官方请求（β=.005 / .01）',pts(x['request-constrained']),pts(x['request-metric-first'])],
        ['持久上一决策（β=.01 / .04）',pts(x['online-constrained']),pts(x['online-metric-first'])]])+
        '<p>只最大化分数的两个 β 和约束工作点都来自最早的开发选择表。'+link(f,'冻结工作点的原生结果')+'</p>')
parts+=['<h3>同一发令频率下的实际代价</h3>']
dense=read(ROOT/'evidence/replan-latency-128/PASS.json')['timing']
lat=[['单张前视的空间动作头',dense['base']],['保存上一计划，逐一评估 64 条',dense['online']],['四帧请求中重建上一计划，评估 64 条',dense['request']],['单图学生，从图像预测历史后果',dense['student']]]
parts.append(tab(['128 个真实请求，单卡单请求','中位数 ms','P95 ms'],[[k,f"{v['median_ms']:.0f}",f"{v['p95_ms']:.0f}"] for k,v in lat]))
parts.append('<p>16 张 PPU-ZW810E 各运行 8 个真实请求。计时从已解码传感器输入开始，含实际视觉前向和动作头，前驱持久状态已准备好。采样间隔为 500 ms。'+link('evidence/replan-latency-128/PASS.json','计时原件')+'</p>')
laz='evidence/lazy-latency-128/PASS.json'
if (ROOT/laz).exists():
    s=read(ROOT/laz);z=s['timing'];rows=[]
    for name,label in [('online','在线'),('request','独立四帧')]:
        d,l=z['dense-'+name],z['lazy-'+name]
        rows.append([label,f"{d['median_ms']:.0f} / {l['median_ms']:.0f}",f"{d['p95_ms']:.0f} / {l['p95_ms']:.0f}",f"{100*l['within_500ms']:.1f}%",f"{l['mean_current_tracks']:.2f}"])
    parts.append('<h3>按分数顺序模拟，能否保留同一个动作？</h3>'+tab(['模式','密集 / 按需中位 ms','密集 / 按需 P95 ms','按需 ≤500ms','按需平均当前候选'],rows)+
        '<p>两种实现的全部发令和在线留存轨迹核对一致。先用视觉基分上界剔除无论如何都不能胜出的候选，每批最多计算 4 条，遇到首条可胜出的兼容轨迹即可停止。'+link(laz,'成对等价性与时延')+'</p>')
parts.append('<h3>哪些决策变化贡献了分数</h3>')
for name,label in [('standard-TUNE-dev','标准输入开发 1,577 场景'),('raw-TEST','原始传感窗 NAVTEST 12,146 场景'),('standard-TEST','标准输入 NAVTEST 12,146 场景')]:
    f=f'results/history-outcome-attribution-v1/{name}.json'
    if not (ROOT/f).exists():continue
    d=read(ROOT/f);r=[]
    for key,c in d['results'].items():
        if 'metric-first' in key:continue
        v=c['effects'];label2='重建前一计划' if key.startswith(('history','request')) else '持久前一决策'
        r.append([label2]+[f"{100*v[k]['mean']:+.3f}" for k in ('current_alone','previous_alone','interaction','total')])
    parts.append('<p>'+label+'，在相同的可见驾驶场景中，逐次替换前一拍和当前拍实际发出的轨迹，分别测量 ePDMS 改变量。两次都使用同一策略时，逐行重算与原生分一致。</p>'+
       tab(['已评测策略','只换当前','只换前一','共同改变的额外量','合计'],r)+'<p>'+link(f,'原生前后轨迹与录制级区间')+'</p>')
paired=[]
for sc,lab in [('TUNE-dev','开发'),('TUNE-confirmation','独立确认'),('TEST','NAVTEST')]:
    z='results/matched-history-terms-v1/'+sc+'.json'
    if not (ROOT/z).is_file():continue
    p=read(ROOT/z);diff=p['online_minus_request']
    paired.append([lab,f"{p['rows']:,}"]+[f"{100*diff[k]['mean']:+.3f}" for k in ('current_alone','previous_alone','interaction','total')])
if paired:
    parts.extend(['<h3>把历史偏好强度固定为同一个 β=.01</h3><p>将持续发令与同请求重建相比，两臂的视觉基分、候选和历史惩罚强度相同。下表衡量在线策略相对独立请求策略的 ePDMS 差。每一行的前三项相加即为总差。</p>',
          tab(['总体','请求数','单换当拍的差','单换前拍的差','两拍共同变化的额外差','总差'],paired),
          '<p>独立确认的 26 个录制上，在线与重建的总差为 +0.286 点，录制聚类 95% 区间 [+0.213,+0.356]。两拍共同变化的额外差为 +0.405 点 [+0.347,+0.468]。'+link('results/matched-history-terms-v1/TUNE-confirmation.json','相同强度的原生核验')+'</p>'])
h='evidence/zero_wave/hug-opened.json'
if (ROOT/h).exists():
    hh=read(ROOT/h)['results'];aa=hh['all'];lo,hi=aa['clustered_ci95']['hdscore']
    parts.append('<h3>HUGSIM 全量零样本闭环</h3><p>该组比较较早冻结的三种子前视动作头和同一 VLM 的原 IL 动作头。436 个场景配置各有 5 个 IL 动作扩散噪声编号，交通种子按场景固定。两个策略在相同初始条件下各自闭环运行，合计 4,360 次。</p>')
    ds=[]
    for k,lab in [('all','全部'),('kitti360','KITTI-360'),('nuscenes','nuScenes'),('pandaset','PandaSet'),('waymo','Waymo')]:
        z=hh[k];ds.append([lab,f"{z['pairs']:,}",f"{z['scores']['il_base']['hdscore']:.4f}",f"{z['scores']['action_head']['hdscore']:.4f}",f"{z['action_minus_il']['hdscore']:+.4f}"])
    parts.append(tab(['数据域','成对回合','同配置 IL','常规动作头','HD-Score 差'],ds)+
              f'<p>按 81 个重建聚类的配对 95% 区间为 [{lo:+.4f}, {hi:+.4f}]。相对提升超过 0.02，绝对 HD-Score 低于委托设定的 0.45。空间头及其历史重规划另有冻结评测。</p><p>'+link(h,'全人口原生分项与开封回执')+'</p>')
parts.append('<p>委托阈值和公开榜单有不同的比较意义。World4Scorer 作者对其 DrivoR 系统报告 NAVTEST 单阶段 ePDMS 91.4，加入上一决策后 93.0。该公开模型另作复核，它的成绩单列。<a href="https://arxiv.org/html/2609.36438v1#S4.SS2">作者论文</a></p>')
parts.append('</section>')
section=''.join(parts)
html=re.sub(r'<section id="standard-request">.*?</section>','',html,flags=re.S)
html=html.replace('<section id="history-formal">',section+'\n<section id="history-formal">',1)
if 'href="#standard-request"' not in html:
    html=html.replace('<a href="#history-formal">','<a href="#standard-request">标准四帧与推理时延</a><a href="#history-formal">',1)
dest.write_text(html)
