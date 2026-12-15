"""Raw cost tables for the explicitly frozen K representatives and official Nav2."""
from pathlib import Path
import json,html
NAMES=['A5_K1','A5_K4','A5_K8','A5_K16','HISTORICAL_K8_FROZEN_V3','OFFICIAL_NAV2_ACTUAL_K32']
def render(R,strict):
 def read(p):return json.loads(Path(p).read_text())
 def h(s):return html.escape(str(s))
 def table(head,rows):return '<div class="tablebox"><table><thead><tr>'+''.join('<th>'+h(x)+'</th>'for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+h(x)+'</td>'for x in row)+'</tr>'for row in rows)+'</tbody></table></div>'
 main=read(R.parent/'1106-il_v2_k32_cross_benchmark_evaluation/deployment_final_v2/ACCEPTANCE.json');base=main['records'][0]['latency_ms']['P50'];records=[];sources=[]
 for r in main['records']:records.append(dict(r,label='IL Base'if r['name']=='IL_BASE'else'正式新主K32',view='前视',params=None))
 for name in NAMES:
  p=R/'deployment_amended_v1'/name/'ACCEPTANCE.json'
  if not p.exists():
   assert not strict,('missing amended raw performance',name)
   continue
  d=read(p);assert d['status']=='PASS_AMENDED_RAW_E2E_AND_TRUE_EPDMS';r=d['record'];records.append(dict(r,label=name,view='原生四视角'if d['official_nav2_no_training']else'前视',params=d['replicas'][0]['parameter_counts']));sources.append(str(p))
 rows=[]
 for r in records:
  v=r['latency_ms'];rows.append([r['label'],r['view'],f"{v['P50']:.2f}",f"{v['P95']:.2f}",f"{v['P50']-base:+.2f}",f"{v['P50']/base:.3f}×",f"{r['peak_allocated_GiB']:.2f}",f"{r['peak_reserved_GiB']:.2f}"])
 out='<section id="rawcost"><h2>不同K与评分参照的原图端到端成本</h2>'+table(['冻结配置','评分输入','P50 ms','P95 ms','相对Base ms','相对Base倍数','峰值分配GiB','峰值保留GiB'],rows)
 out+='<p>同型号单卡、batch=1、同128个分层场景、32次暖机、每场景5次计时。计时从JPEG字节和车辆状态可用至最终轨迹回到主机；每次重新解码并计算视觉/VLM，磁盘读取和预取等待另列。16张卡各运行独立单卡副本，主表预先指定card0，全部副本保留，不挑最快卡。不同K使用各自冻结权重，不能由候选数量或注意力复杂度推算延时。</p>'
 out+='<p>正式新主及Base复用相同函数、相同场景及同型号设备的已验收结果；新配置不引入未经过全量选择核查的仿射近似。所有候选仍联合评分，三步辅助不作为原动作头前缀。原生Nav2对照直接返回已生成的选中S0轨迹。历史K8与A5 K8的固定物理偏置相同，全量真实候选反馈也逐位一致；它们的训练种子、A权重和计时运行不同，分别标明，不用一套模型的计时代替另一套。</p>'
 names=dict(preprocessing='图像和状态预处理',input_transfer='输入传输',recogdrive_visual='ReCogDrive视觉',recogdrive_language='VLM语言及接口',drivor_visual='DrivoR视觉及状态编码',expert_construction='修复构造',candidate_behavior='候选行为/轨迹及查询',joint_scoring='联合评分',final_action='最终动作',output_transfer='输出传输')
 for r in records:
  out+='<details><summary>'+h(r['label'])+'：分段、并行与参数</summary>'+table(['部分','P50 ms','P95 ms','逐请求占比中位数'],[[names.get(k,k),f"{v['P50']:.2f}",f"{v['P95']:.2f}",f"{v['median_percent']:.2f}%"]for k,v in r['components'].items()])
  out+=table(['并行重叠P50 ms','候选结束后等待视觉P50 ms','未归属P50 ms','原图读取P50 ms','预取等待P50 ms'],[[f"{r[k]['P50']:.2f}"for k in ['overlap_ms','wait_for_scene_after_auxiliary_ms','unattributed_ms','storage_read_ms','input_prefetch_wait_ms']]])
  if r['params']:out+=table(['模块','参数量'],[[k,f'{v:,}']for k,v in r['params'].items()])
  out+='<p>分段事件可相互重叠，分段P50和占比不得简单相加成端到端时延。原图输出逐例与冻结候选反馈核对，并独立重新评分128例×五噪声；这不是重新进行全TEST原图评价，也不代表车端部署实测。</p></details>'
 out+='<details><summary>独立接受入口</summary>'+''.join('<p><code>'+h(p)+'</code></p>'for p in sources)+'</details></section>'
 identity=read(R/'resources/K8_PHYSICAL_AND_FEEDBACK_IDENTITY_V1.json');assert identity['all_arrays_byte_exact'] and identity['all_115434_scenes_checked']
 out+='<details><summary>历史K8与A5 K8的身份核查</summary><p>同序九个固定偏置以及全115434场景的delta、轨迹、六分项、真实terms、条件分数和邻接edge数组均逐位相同，行为教师归档SHA也相同；这部分真实候选反馈可共享。训练种子和已学习A张量不同，因此仍分别测量模型开销，不用专家库身份推导学习权重或计时相同。</p><p><code>'+h(str(R/'resources/K8_PHYSICAL_AND_FEEDBACK_IDENTITY_V1.json'))+'</code></p><p><code>'+h(str(R/'resources/K8_MODEL_IDENTITY_CLARIFICATION_V1.json'))+'</code></p></details>'
 return out
