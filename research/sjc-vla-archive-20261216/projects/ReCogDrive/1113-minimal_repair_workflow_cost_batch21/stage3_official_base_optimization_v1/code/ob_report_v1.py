"""Add the coherent official/graph comparison, retaining the complete stage two."""
from ob_common_v1 import *
import base64,io,html


def fmt(x,n=3):return format(float(x),f',.{n}f')
def table(headers,rows,left=()):
 def cell(tag,i,x):return '<'+tag+(' class="left"' if i in left else '')+'>'+str(x)+'</'+tag+'>'
 return '<div class="scroll"><table><thead><tr>'+''.join(cell('th',i,x) for i,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(cell('td',i,x) for i,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def fold(title,body):return '<details><summary>'+title+'</summary>'+body+'</details>'


def main():
 d=read(ROOT/'analysis/SUMMARY_V1.json');costs=read(ROOT/'analysis/POOL_COSTS_V1.json');official=read(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json');graph=read(ROOT/'acceptance/GRAPH_RAW_TIMING_V1.json');test=read(ROOT/'acceptance/FULL_TEST_EQUIVALENCE_V1.json')
 names={'OFFICIAL_IL_BASE':'纯官方 IL Base','CACHED_IL_BASE':'已有缓存 IL Base','MAIN_REFERENCE':'原主方法：第二阶段复用','MAIN_GRAPH':'当前主方法：等价图执行'}
 labels=['Official IL','Cached IL','Prior repair','Graph repair'];rows=d['models'];new=rows[-1];old=rows[2]
 body=['<section id="official-and-graph"><h2>当前部署：纯官方参照与等价图执行</h2>',
  '<p class="muted">第三阶段证据冻结：'+html.escape(d['time'])+'。本节完成新增官方代码比较；后文完整保留第二阶段的原始部署复测与计算量证据。</p>',
  f'<p>保持正式 D48／K32／λ1、A E4／F E4 和全部专家选择不变，当前原图单卡 P50／P95 为 <b>{fmt(new["P50_ms"],2)}／{fmt(new["P95_ms"],2)} ms</b>。相对纯官方IL Base，P50差为 <b>{new["delta_official_P50_ms"]:+.2f} ms</b>，满足事前“增加不超过25 ms”的停止条件；相对已有缓存Base，增加{fmt(new["delta_cached_Base_P50_ms"],2)} ms。已停止新增优化版本。</p>',
  f'<p>全TEST的<b>12,146个场景专家选择、60,730条最终原G轨迹均逐位相同</b>，正式 ePDMS 保持 {test["original_ePDMS"]:.6f}。这次没有训练模型、改变修复库或按TEST重新选择科学权重；只改变原有计算的执行方式。</p>']
 metric_rows=[]
 for r in rows:
  metric_rows.append([names[r['name']],fmt(r['TEST_ePDMS'],4),fmt(r['P50_ms']),fmt(r['P95_ms']),fmt(r['allocated_GiB'],4)+(' †' if r['name']=='MAIN_GRAPH' else ''),fmt(r['reserved_GiB'],4),fmt(r['TFLOP_per_request'],6),fmt(r['PFLOP_per_request'],8),f'{r["delta_official_P50_ms"]:+.3f}'])
 body.append(table(['路线／实现','既有完整TEST','P50 ms','P95 ms','allocated GiB','reserved GiB','TFLOP/请求','PFLOP/请求','P50相对纯官方ms'],metric_rows,left=(0,)))
 body.append('<p class="notice"><b>显存 †：</b>图执行的临时工作区在捕获期分配，replay不会重新走Python分配器。5.301 GiB是本次稳态replay的PyTorch peak allocated统计，不能据此声称完整工作集或部署显存降到了5.30 GiB；本次同时观察到9.125 GiB reserved。后者包含图私有池与常规缓存，也不是整卡驱动占用。图执行不是本阶段的显存优化结论。</p>')
 body.append('<p>“纯官方”保留官方Agent原图在线路径、词表投影、所有层隐藏状态返回和原生G五步，不使用自定义动作K/V缓存；“已有缓存Base”保留第二阶段的优化实现。新增官方与图执行结果采用同型号、相同输入和单卡协议，但来自不同占卡分配，原主方法按要求直接复用第二阶段，没有重测。缓存Base没有采用本轮执行图，不能把这张表解释成所有路线应用同等工程处理后的方法固有开销。</p>')
 os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/report_mpl')
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 figure,axes=plt.subplots(1,3,figsize=(13,3.8));colors=['#687a8b','#517e9d','#bc8251','#218b82']
 for ax,values,title in [(axes[0],[r['P50_ms'] for r in rows],'Raw JPEG latency: P50 (ms)'),(axes[1],[r['TFLOP_per_request'] for r in rows],'Algorithmic TFLOP / request'),(axes[2],[r['reserved_GiB'] for r in rows],'Peak reserved memory (GiB)')]:
  bars=ax.bar(labels,values,color=colors,width=.65)
  for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{value:.2f}',ha='center',va='bottom',fontsize=8)
  ax.set_title(title,fontsize=10);ax.tick_params(axis='x',labelrotation=20,labelsize=8);ax.set_ylim(0,max(values)*1.18);ax.spines[['top','right']].set_visible(False)
 figure.tight_layout();folder=ROOT/'analysis/report_v1';folder.mkdir(parents=True,exist_ok=False);figure.savefig(folder/'official_and_graph.svg',bbox_inches='tight');figure.savefig(folder/'official_and_graph.png',dpi=180,bbox_inches='tight');plt.close(figure)
 body.append('<img class="figure" alt="官方与缓存Base、原主方法和等价图执行的成本比较" src="data:image/png;base64,'+base64.b64encode((folder/'official_and_graph.png').read_bytes()).decode()+'">')
 body.append('<h3>减少的是等待与启动开销，计算任务没有被删掉</h3>')
 body.append(f'<p>相对第二阶段原主方法，P50减少{fmt(old["P50_ms"]-new["P50_ms"],2)} ms（{fmt(100*(1-new["P50_ms"]/old["P50_ms"]),2)}%）。A仍然分别预测全部33候选的三步行为；F仍进行一次完整联合评分；最后只对所选条件执行一次原G五步。没有把A直接输出或其三步状态充当原G的前缀。</p>')
 body.append(table(['执行变化','原来的开销','为什么不改变科学方法'],[
  ['固定长度位置索引','每个动作块重新计算位置最大值并读回CPU；A/G合计128次这种读回','仍使用原cos/sin缓存、原位置索引及gather。动作注意力源码固定构造arange(8)，只去掉冗余长度检查'],
  ['五个DDIM调度值','每步从GPU标量构造时刻张量','相同五个整数作为CPU调度元数据，实际送入网络的GPU时刻张量不变'],
  ['冻结EtaFixed','每步算输入无关常量，再eta.item读回、重新填充设备Tensor','仅调用原函数一次，保留完全相同的FP32结果；不改参数、采样系数或随机噪声'],
  ['A3／所选G5执行图','每次从Python重复提交相同序列的内核','输入状态、mask、候选偏移与本次噪声每次更新；图只复用执行计划，权重／精度／算子顺序与组件职责保持'],
 ],left=(0,1,2)))
 body.append('<p>这些改动联合作用，本阶段没有把每一项的毫秒收益独立隔离，不能把约85 ms全部归因于某一个同步点。同类工程也可能帮助Base；这里先按用户要求提供纯官方和已有缓存两个参照，没有继续给Base展开新优化搜索。</p>')
 body.append('<h3>等价核验覆盖到哪里</h3>')
 candidate=read(ROOT/'acceptance/ALL_33_PANEL_CANDIDATES_V1.json')
 body.append(table(['核查','本阶段结果'],[
  ['科学身份','原IL／G、A/F、专家库、λ、alpha／mask／限幅、v2系数和S0场景固定选择协议全部冻结'],
  ['DSW与真实16卡','包括小分差场景，五噪声逐例核查；真实16卡门通过后才进行正式计算'],
  ['128原图面板的全部候选',f'128×33份A行为与原始原图基准核查，最大坐标差{candidate["maximum_error"]:.9f}；最终选择与轨迹一致'],
  ['完整TEST决策','12,146例均联合评价33候选，专家选择全部与正式配置一致'],
  ['完整TEST行为','实际执行60,730次最终原G，逐例逐位等于既有完整候选反馈中的对应轨迹'],
  ['真实官方ePDMS','全策略输入逐位相同，因此NC／DAC及相邻帧EC保持，均分与逐例误差均为0；复用原接受的完整策略评价，未用条件评分冒充全策略'],
 ],left=(0,1)))
 body.append(f'<p>内部网络分数向量的最大差为{test["maximum_score_error"]:.9f}，分项logit最大差{test["maximum_logit_error"]:.9f}；这些是网络内部数值，<b>不是PDMS分数误差</b>。没有宣称所有中间Tensor逐位相同。正式选择和最终轨迹的全TEST等价是接受依据，不按新的TEST分数挑工程版本。</p>')
 body.append('<p>完整TEST的科学核查复用未变化的VLM接口与前视DINO缓存，A/F及原G五噪声实际重新执行。正式延时则每次从原JPEG重新解码并重新运行视觉／VLM，两种路径严格分开；不拿缓存输入的正确性运行充当原图性能。</p>')
 stage_rows=[]
 for r in d['graph_stage_intervals']:stage_rows.append([r['label'],fmt(r['mean']),fmt(r['P50']),fmt(r['P95'])])
 body.append(fold('新实现的分段、重叠与输入边界',table(['实际区间','平均ms','P50 ms','P95 ms'],stage_rows,left=(0,))+
  f'<p>原视觉包含在整个VLM调用内，已先去掉嵌套重复再计算重叠。新实现区间重叠均值{fmt(d["genuine_overlap_ms"]["mean"])} ms，未归属均值{fmt(d["unattributed_ms"]["mean"])} ms；不把各段简单相加。候选段包含查询编码，最终段仍为独立原G五步。</p>'+
  '<p>主边界是JPEG字节与车辆状态可用到主机轨迹，包含每次解码、变换、传输和全部神经计算。磁盘与预取等待仍单列；不清公共页缓存。各自均128例、32暖机、5次重复，card0事前固定，保留16副本，不挑最快卡。</p>'))
 replicas=[]
 for r in graph['replicas']:replicas.append([r['rank'],fmt(r['P50_ms']),fmt(r['P95_ms']),fmt(r['peak_allocated_bytes']/2**30,4),fmt(r['peak_reserved_bytes']/2**30,4)])
 body.append(fold('新的16个单卡副本与配对时延差',table(['卡','P50 ms','P95 ms','replay allocated GiB †','reserved GiB'],replicas)+
  f'<p>同场景、五次重复保留后，平均时延差相对纯官方为{fmt(d["scene_paired_mean_delta_ms"])} ms，场景bootstrap 95%区间{fmt(d["scene_paired_timing_mean_CI95"][0])}～{fmt(d["scene_paired_timing_mean_CI95"][1])} ms。它不是设备配对或训练种子区间；官方与图执行的实际节点／日期记录在各自COMPLETE硬件字段，不隐去分配差异。</p>'))
 memory=[]
 for r in rows:memory.append([names[r['name']],r['peak_allocated_bytes'],fmt(r['allocated_GB'],6),fmt(r['allocated_GiB'],6),r['peak_reserved_bytes'],fmt(r['reserved_GB'],6),fmt(r['reserved_GiB'],6)])
 body.append(fold('显存原始bytes与GB／GiB换算',table(['路线','allocated bytes','GB','GiB','reserved bytes','GB','GiB'],memory,left=(0,))+'<p>GB=10⁹ bytes，GiB=2³⁰ bytes。图执行的allocated统计不可单独用于声称显存节约；reserved、捕获期工作区及驱动上下文的含义另行区分，未测量的驱动整卡占用不填作零。</p>'))
 body.append(fold('算法计算量、一次性计算及计数边界',f'<p>纯官方实际128例算子图逐例剖析为{fmt(rows[0]["TFLOP_per_request"],9)} TFLOP／请求，保留真实词表投影和每步重复条件计算，不能沿用第二阶段缓存Base的15.3134 TF。</p>'+
  f'<p>新主方法为{fmt(new["TFLOP_per_request"],12)} TFLOP／请求。执行图replay不回调Python计数器，不能把它错误计为0；复用第二阶段已审核的完整128例算法图，所有浮点矩阵、注意力、激活及shape不变，只移出了5次输入无关EtaFixed，共25个按原计数约定的标量运算。一次Eta计算5 FLOPs单列。额外静态输入拷贝和整数位置最大值不混作浮点乘加。</p>'+
  '<p>原固定专家16份33×384常量投影仍为811,008 bytes、155,713,536 FLOPs的一次性准备；本场景K/V继续每场景重算。图捕获与暖机另计实际资源，不摊进640次稳态请求，也不当作训练。新图的持久工作区由reserved如实呈现。</p>'+
  '<p>一次乘加=2 FLOPs。注册矩阵与标量估算仍分开，bicubic位置网格268,435,456 FLOPs的保守上界继续单列；不冒充硬件指令计数或TFLOP/s。源码中ETA计数与原完整计数的SHA及算子清单保留。算法计算量几乎不变而延时下降，正是消除主机同步与提交开销的结果。</p>'))
 attempts=[['CPU图像patch并行','16例CPU输入逐位一致，约70→64ms；只作为小面板诊断','不足以单独兑现目标，未采用或正式测速'],
  ['执行图捕获工程','私有DrivoR导入、RoPE读回、DDIM标量、Eta.item依次暴露','保留全部日志/代码；在DSW修复可捕获条件，不改公共环境'],
  ['完整TEST启动器','旧门路径版本未更新，GPU worker创建前失败','新任务／新代码只改启动门路径，DSW和科学worker AST不变'],
  ['最终图版本','40次DSW、正式16卡、128原图与全TEST接受','达到25ms目标后停止，不继续调精度／网络或扩大搜索']]
 body.append(fold('工程尝试、失败与没有继续做的优化',table(['方向','实际观察','处理'],attempts,left=(0,1,2))))
 task_rows=[]
 for r in costs['tasks']:task_rows.append([r['task'],r['status'],fmt(r['wall_seconds']/60,2),fmt(r['GPU_hours'],5),fmt(r['reserved_CPU_hours'],5)])
 body.append(fold('本阶段独立资源账与禁填充核查',f'<p>已完成公共任务累计{fmt(costs["totals"]["GPU_hours"],5)} GPU-h、CPU预留核时{fmt(costs["totals"]["reserved_CPU_hours"],5)}；失败尝试保留。不是模型训练卡时，也不是实际CPU忙时或账单。当前纯CPU报告任务自身终值在结束前未纳入完成账，DSW工程时间未完整计量，不伪称零。</p>'+
  f'<p>成功测量／核查均exclusive并通过禁填充门，检查{costs["no_fill_public_claims_checked"]}条实际填充claim，同节点分配区间无重叠。其他节点的在途训练没有被停止。旧未领取任务完整归档，未虚报其计算成本。</p>'+table(['任务','状态','墙钟min','GPU-h','CPU预留核时'],task_rows,left=(0,))))
 paths=[ROOT/'acceptance/OFFICIAL_BASELINE_V1.json',ROOT/'acceptance/GRAPH_RAW_TIMING_V1.json',ROOT/'acceptance/FULL_TEST_EQUIVALENCE_V1.json',ROOT/'acceptance/ALL_33_PANEL_CANDIDATES_V1.json',ROOT/'source_audit/OFFICIAL_PACKAGE_V1.json',ROOT/'analysis/SUMMARY_V1.json',ROOT/'code/ob_main_graph_v5.py',ROOT/'source_audit/SECOND_STAGE_REPORT.html']
 body.append(fold('复现入口与版本来源','<p>官方源码固定在 <a href="https://github.com/xiaomi-research/recogdrive/tree/5831ee83c7a6a40bf6919715b96b0e9ba2b48335/navsim/agents/recogdrive">commit 5831ee83</a>，本地16个Python文件逐Git blob核查。原样运行Agent.compute_trajectory，只有外层字节供给、噪声设定和计时／显存／分段记录。输入像素、Token、mask、位置以及原IL头均已与接受的基准核对。</p>'+''.join('<p><code>'+html.escape(str(p.relative_to(W)))+'</code></p>' for p in paths)+
  '<p>实施顺序：固定S2模型与源码SHA→官方路径DSW→真实16卡与完整128计时/独立FLOPs→按25ms门决定是否优化→图版本DSW及16卡→新原图正式计时与完整TEST重放→独立数据/单位/来源/禁填充/页面核查。既有第二阶段报告按原SHA保存，第一阶段成本报告不改。</p>'))
 body.append('</section>');section=''.join(body)
 source=ROOT/'source_audit/SECOND_STAGE_REPORT.html';old_page=source.read_text();assert old_page.count('<section id="results">')==1
 nav='<a href="#official-and-graph">纯官方与当前部署</a>'
 page=old_page.replace('<nav><strong>推理成本复核</strong>','<nav><strong>推理成本复核</strong>'+nav,1).replace('<section id="results">',section+'<section id="results">',1)
 page=page.replace('<title>第21批第二阶段｜原图部署与推理计算量</title>','<title>第21批｜原图部署与等价工程实现</title>',1).replace('第21批 · 第二阶段 · 单前视 · 原图部署','第21批 · 第二、三阶段 · 单前视 · 原图部署',1)
 destination=folder/'inference_cost.html';destination.write_text(page)
 save(ROOT/'analysis/report_v1/COMPLETE.json',dict(status='STAGED_S3_INFERENCE_REPORT_REQUIRES_INDEPENDENT_QA',time=stamp(),report=ref(destination),stage3_section=section,
  nav=nav,stage2_snapshot=ref(source),summary=ref(ROOT/'analysis/SUMMARY_V1.json'),plot=ref(folder/'official_and_graph.png')))
 print('B21_S3_REPORT_STAGED',destination,flush=True)


if __name__=='__main__':main()
