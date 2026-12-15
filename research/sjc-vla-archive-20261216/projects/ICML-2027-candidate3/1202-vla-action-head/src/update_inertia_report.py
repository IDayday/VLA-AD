"""Expose the recorded-window and persistent-history scores alongside the standard API verification status."""
from pathlib import Path
from residual_panel import ROOT,read,sha

dest=ROOT.parent/'doc/work-output/1202-vla-action-head/index.html'
ref='../../../1202-vla-action-head/'
def link(f,n):return f'<a href="{ref}{f}">{n}</a>'
def pp(x):return f'{100*x:.3f}'
def raw(scope):return read(ROOT/f'evidence/credit_inertia/opened-{scope}.json')['primary_policy_minus_beta0']
test=raw('TEST');hard=raw('NAVHARD');labels={'base':'同一空间头，β=0','history-ctra':'四帧原始窗 · 车辆动力学参考',
 'history-previous-vla':'四帧原始窗 · 重建上一条 VLA 计划','online-memory':'有状态 · 上次实际发出的计划'}
rows=[]
for n,label in labels.items():
 vals=[]
 for table,k in [(test,'PDMS'),(test,'ePDMS'),(hard,'two_stage_ePDMS')]:
  val=table['online-memory'][k]['beta0'] if n=='base' else table[n][k]['absolute'];vals.append(pp(val))
 rows.append('<tr><td>'+label+'</td>'+''.join('<td>'+v+'</td>' for v in vals)+'</tr>')
section=f'''<section id="history-formal"><h2>完整 NAVTEST 与 NavHard 上的历史惯性</h2>
<p class="result">在 NAVTEST 全部 12,146 个场景上，空间动作头沿用上一条实际下发计划的有状态版本达到 90.842 ePDMS，超过委托设定的 90.7。独立处理四帧原始传感器窗时，重建上一条 VLA 计划的版本达到 90.455。官方单请求接口的输入核查和重新评分单列。</p>
<div class="flow"><table><thead><tr><th>部署时的历史输入</th><th>NAVTEST PDMS</th><th>NAVTEST ePDMS</th><th>NavHard 双阶段 ePDMS</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>有状态版本相对同动作头的 NAVTEST ePDMS 增益为 1.049 分（44 个录制的配对 95% 区间 0.871 至 1.231）。四帧原始窗版本增益为 0.662 分（0.536 至 0.792）。有状态版本在 NavHard 达到 44.331，距 45 还有 0.669 分；每个原始或合成分支独立初始化。两者都使用已发表的历史惯性惩罚，阈值验收和新方法归因需分别核对。</p>
<p>官方 AgentInput 提供局部平面位姿、速度、加速度、导航和传感器。原始传感器窗版本使用了原日志的四元数与时间戳。新复验由官方对象直接生成当前与历史候选，采用预定单位车体标定并逐帧稽核。{link('notes/inference-visibility.md','输入字段与适用范围')} · {link('evidence/credit_inertia/opened-TEST.json','NAVTEST 逐项原生结果')} · {link('evidence/credit_inertia/opened-NAVHARD.json','NavHard 开封与两阶段分项')} · {link('evidence/credit_inertia/opened-TUNE-confirmation.json','独立确认')}</p></section>'''
d=dest.read_text()
start=d.find('<section id="history-formal">')
if start>=0:d=d[:start]+d[d.index('<section id="formal-results">',start):]
d=d.replace('<section id="formal-results">',section+'\n<section id="formal-results">',1)
if 'href="#history-formal"' not in d:d=d.replace('<a href="#formal-results">','<a href="#history-formal">历史策略正式成绩</a><a href="#formal-results">',1)
old='已在完整 NAVTEST 与 NavHard 评价第一批冻结策略。原生分高于公开驾驶 VLA 的原动作头，距委托目标最近的是单阶段 ePDMS，相差 0.91 点。'
d=d.replace(old,'完整 NAVTEST 与 NavHard 的正式结果已按运行时可用的信息分别核对。空间动作头保存上一条实际计划时，单阶段 ePDMS 为 90.842；重建上一条计划的四帧原始窗版本为 90.455。')
dest.write_text(d)
