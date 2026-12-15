"""Evidence-led batch13 status reports; no model inference or queue mutations."""
from b13_common import *
import html
from b13_report_extensions import critical_section,mixed_sections,il_v1_sections,front_end_to_end_section,multi_sections
def e(v):return html.escape(str(v))
def table(headers,rows):
 left={i for i,h in enumerate(headers) if h in ['本次起点','允许更新','共享条件','核查','状态','检查','环节','说明','初始化与来源','固定条件','作用','限制','证据','拟合配对来源','判断','检验','比较','结论','证据边界','实现','代表','参数与来源','用途与边界','位置','冻结口径','报告','主模型','规模及边界']}
 def cell(tag,x,i):return '<'+tag+(' style="text-align:left"' if i in left else '')+'>'+e(x)+'</'+tag+'>'
 return '<table><thead><tr>'+''.join(cell('th',x,i) for i,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(cell('td',x,i) for i,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table>'
def write(name,title,sections,finalizing=False,notice=None):
 folder=W/'doc/work-output'/ROOT.name;folder.mkdir(parents=True,exist_ok=True);p=folder/name
 if not finalizing:
  for registry in [ROOT/'resources/REPORT_FINALIZATION.json',ROOT/'resources/REPORT_FINALIZATION_EXTENSIONS.json']:
   frozen=read(registry).get('finalized_files',{}).get(name) if registry.exists() else None
   if frozen:
    assert p.exists() and sha(p)==frozen['artifact']['sha256'],'Finalized report changed; preserve it and explicitly revise its registered version: '+str(p)
    return ref(p)
 if p.exists():
  history=ROOT/'report_history';history.mkdir(exist_ok=True);old=history/(name+'.'+str(time.time_ns())+'.html');old.write_bytes(p.read_bytes())
 toc=''.join(f'<a href="#s{i}">{e(h)}</a>' for i,(h,_) in enumerate(sections));body=''.join(f'<section id="s{i}"><h2>{e(h)}</h2>{s}</section>' for i,(h,s) in enumerate(sections))
 document=('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'''+e(title)+'''</title><style>body{margin:0;background:#f3f6fa;color:#1f2d3b;font:16px/1.75 system-ui,sans-serif}nav{position:fixed;top:35px;left:25px;width:205px}nav a{display:block;color:#37566d;padding:7px;text-decoration:none}main{margin:35px 4% 60px 255px;max-width:1200px}header,section{background:white;padding:25px 30px;margin-bottom:22px;border-radius:12px;border:1px solid #e1e8ee}h1{font-size:29px}h2{font-size:21px;color:#14536c}table{border-collapse:collapse;width:100%;font-size:14px;margin:15px 0}td,th{text-align:center;border-bottom:1px solid #dce4ec;padding:10px}th{background:#eaf1f7}details{background:#f4f7fa;padding:12px;margin-top:15px}code{overflow-wrap:anywhere;font-size:13px}.note{border-left:4px solid #d79d33;padding:12px;background:#fff8e9}@media(max-width:850px){nav{position:static;width:auto;padding:12px}main{margin:12px}header,section{padding:18px}}</style><nav><b>第十三批 · 方法定型</b>'''+toc+'''</nav><main><header><h1>'''+e(title)+'</h1><p>更新：'+e(stamp())+' · 第十三批证据持续更新</p><p class="note">v1核心工作流已冻结；当前推进核心消融和IL-v2迁移。基模收益、特权反事实与普通修复收益分开报告。</p></header>'+body+'</main></html>')
 document=document.replace('第十三批证据持续更新','本阶段已完成并验收 · 正式定稿' if finalizing else '本报告持续更新')
 stage_notice=notice or ('本报告所覆盖的实验与评价已经完成验收；其他研究阶段按各自报告的状态单独交付。' if finalizing else '主流程、IL/v2迁移与合成RL续训已完成；前端端到端消融、IL/v1.1及续训后修复重建各自独立记录。')
 document=document.replace('v1核心工作流已冻结；当前推进核心消融和IL-v2迁移。基模收益、特权反事实与普通修复收益分开报告。',e(stage_notice))
 if (RUN/'workflow/FINAL_ACCEPTANCE.json').exists():
  document=document.replace('IL正式迁移正在进行。','IL单阶段流程已完成重复验收。').replace('拟合提案仍须经过真实行为验收。','拟合提案已完成全量真实行为及普通模型验收。')
 if (ROOT/'ACCEPTANCE.json').exists():
  document=document.replace('v1核心工作流已冻结；当前推进核心消融和IL-v2迁移。','v1核心工作流、核心消融、IL-v2迁移及合成RL后修复重建均已完成验收。')
 p.write_text(document)
 return ref(p)
def main():
 model=read(ROOT/'resources/V2_BASE_SELECTION.json');rows=[]
 for pop in ['TEST','TUNE','TRAIN','NAVHARD']:
  p=IL/f'audit/{pop}/COMPLETE.json'
  if p.exists():
   d=read(p);rows.append([pop,f"225组／{d['scenes']:,}帧" if pop=='NAVHARD' else d['scenes'],f"{d['IL']:.4f}",f"{d['RL']:.4f}",f"{d['delta']:+.4f}"])
  else:rows.append([pop,'待独立评价验收','—','历史参照','—'])
 gates=[]
 for label,path in [('DSW梯度／零干预',RUN/'engineering/DSW_r001/rank000/COMPLETE.json'),('双EC边际与官方聚合',RUN/'engineering/TRIPLET.json'),('三档24步完整链路',RUN/'engineering/DSW_OPTIMIZATION_GATE.json'),('真实16卡',RUN/'engineering/REAL16_GATE.json'),('IL原G显式随机链',RUN/'behavior_teacher/COMPLETE.json'),('D48数学内核',RUN/'engineering/EXPERT_MATH_GATE.json')]:gates.append([label,read(path)['status'] if path.exists() else '待完成'])
 status=[]
 for label,path in [('TRAIN失败清单',RUN/'pairs/CASES.json'),('96例先导',RUN/'pairs/PILOT_ACCEPTANCE.json'),('初始全量配对（并行准备，已落盘）',RUN/'pairs/FULL_ACCEPTANCE.json')]:
  d=read(path) if path.exists() else {};status.append([label,d.get('status','等待依赖'),d.get('scenes','—')])
 evidence='<details><summary>来源与复核路径</summary><p><code>'+e(ROOT/'PLAN.md')+'</code></p><p><code>'+e(ROOT/'resources/READINESS.json')+'</code></p><p><code>'+e(IL/'audit')+'</code></p><p><code>'+e(RUN/'engineering')+'</code></p></details>'
 refs=[]
 core=ROOT/'stage0_sources';audit=read(core/'V1_CORE_SOURCE_AUDIT.json');stats=audit['source_statistics'];coregates=[]
 for label,path in [('基础动作头与自然训练数据',core/'V1_CORE_SOURCE_AUDIT.json'),('原G／专家轨迹与状态重放',core/'V1_REPLAY_GATE.json'),('初始化及更新参数登记',core/'INITIALIZATIONS.json'),('会话划分',core/'MODEL_AND_DATA_SPLITS.json'),('两课程真实16卡',ROOT/'stage1_workflow/REAL16_GATE.json'),('预测和评分端到端工程门',ROOT/'stage1_workflow/PREDICTION_AND_SCORER_GATE.json')]:coregates.append([label,read(path)['status'] if path.exists() else '准备中'])
 refs.append(write('stage0_sources_and_protocol.html','主方法的来源、谱系与可复用边界',[
 ('先确定主方法','<p><b>v1核心工作流已从声明的基础权重重建并验收。</b>直接三步A→前视F/H适配，完整验证选择1.5倍固定力度；三seed训练、验证和测试均已完成。前端消融与IL-v2迁移继承该配方，合成RL作为独立扩展。</p>'),
 ('清楚的起点',table(['模块','本次起点','允许更新'],[['原驾驶模型G','官方ReCogDrive RL权重','不更新'],['辅助行为模型A','复制原G，新增噪声适配为零','参与前向的辅助规划模块；不改原G'],['专家库','同场景配对差分D48／全维先聚类K8，固定8算子','S1不重新搜索'],['前视评分F／H','原生DrivoR发布权重','仅评分交互和六分项头'],['视觉、轨迹投影P、车辆编码','对应原生冻结权重','不更新']])+'<p>新后训练只用真实数据；不把基础权重本身的全部预训练数据来源写成已重新审计。</p>'),
 ('历史结果怎么用','<p>92.4967是非CEM历史潜力参照，包含训练期合成辅助；92.6671使用CEM追加库，只作扩展。两者均不充当本批纯真实、从声明起点重建的主成绩。</p><details><summary>历史依赖为何不能直接隐藏成初始化</summary><p>历史强模型经过两步辅助训练、三步拆分、增强库评分适配、任务校准和F/H续训；部分版本还有推理时移除的训练辅助。允许把确有必要的步骤重建成正式课程，但不能直接读取这些探索父权重，再声称流程已经简化。</p></details>'),
 ('数据与工程证据',table(['训练样本','场景数','Base均分','失败比例'],[[k,v['scenes'],f"{v['Base_PDMS']:.4f}",f"{100*v['failure_fraction']:.2f}%"] for k,v in stats.items()])+table(['核查','状态'],coregates)+evidence)]))
 core_rows=[]
 for course in ['DIRECT3','TWO_TO_THREE']:
  name=course+'_S20261026';run=ROOT/'stage1_workflow/runs'/name/'formal';n=len(list(run.glob('epoch*/COMPLETE.json')));score=ROOT/'stage1_workflow/scorers'/name/'formal';d=read(score/'COMPLETE.json') if (score/'COMPLETE.json').exists() else {};main=d.get('main_epoch');values=[]
  for pop in ['TUNE','TEST']:
   p=score/f'epoch{main}/evaluation/{pop}/COMPLETE.json';values.append(f"{read(p)['PDMS']:.4f}" if p.exists() else '等待完整评价')
  core_rows.append([course,f'{n}/4',*values])
 three=ROOT/'stage1_workflow/THREE_SEED_ACCEPTANCE.json';summary=read(three) if three.exists() else None
 if summary:
  core_rows=[]
  for course in ['DIRECT3','TWO_TO_THREE']:
   entries={x['population']:x for x in summary['summary'] if x['course']==course};core_rows.append([course,'3/3',f"{entries['TUNE']['PDMS_mean']:.4f}",f"{entries['TEST']['PDMS_mean']:.4f} ± {entries['TEST']['PDMS_seed_SD']:.4f}"])
 refs.append(write('stage1_reproducible_workflow.html','从基础权重重建：直接三步，还是两步转三步？',[
 ('这轮要回答什么','<p>用相同起点、样本和预算，确认历史两步预热是否必要。只有完整评分后的真实PDMS能决定课程，行为MSE只是诊断。</p>'),
 ('两组课程',table(['课程','第1—2轮','第3—4轮','共享条件'],[['DIRECT3','三步2＋2＋1','三步2＋2＋1','自然真实32,768例；原G最终状态监督'],['TWO_TO_THREE','两步2＋3','三步2＋2＋1','相同样本、批次顺序和4轮曝光']])+'<p>两组第3轮均重置优化器，A学习率1e-5；末轮固定后，F/H均从原生DrivoR起步，在完整TRAIN训练4轮，完整TUNE含E0选模，再完整TEST。学生只看当前前视。</p><p>本轮直接使用真实六分项与分差加权排序，不额外训练前视软教师。原G行为教师与真实评分标签是两种不同监督。</p>'),
 ('当前完整结果',table(['课程','训练seed覆盖' if summary else 'A已完成轮次','验证PDMS','测试PDMS'],core_rows)+('<p>均为三训练seed的验证主权重，测试±为训练seed标准差，不是会话置信区间；Base测试90.4793。直接三步平均提高1.8301，首seed两步→三步92.3408只是该seed观察，不能替代三seed均值。</p>' if summary else '<p>当前是首个训练种子的课程比较，未达到三seed稳定性结论。工程短训不计入正式结果。</p>')),
 ('判断和后续依赖',('<p><b>采用直接三步。</b>完整TUNE三seed均值略高，且没有证据说明必须加入两步预热。这个判断只适用于当前初始化、预算与监督，不是证明所有课程无效。正式工作流为：原G初始化A直接三步4轮 → 从原生DrivoR初始化前视F/H训练4轮 → TUNE选模。</p>' if summary else '')+'<p>相同流程三档力度已完整比较，验证选择λ＝1.5；详见力度与主结果报告。核心前端消融与IL-v2正式选择训练继承已确定的方法。</p>'+evidence)]))
 doses=[]
 for label,factor in [('L1',1.),('L15',1.5),('L2',2.)]:
  names=[f'DIRECT3_S{s}' if label=='L1' else f'MAIN_{label}_S{s}' for s in [20261026,20261027,20261028]];values=[]
  for name in names:
   run=ROOT/f'stage1_workflow/scorers/{name}/formal'
   if (run/'COMPLETE.json').exists():
    epoch=read(run/'SELECTION.json')['epoch'];values.append([read(run/f'epoch{epoch}/evaluation/{p}/COMPLETE.json')['PDMS'] for p in ['TUNE','TEST']])
  if len(values)==3:
   doses.append([factor,'3/3',f"{sum(x[0] for x in values)/3:.4f}",f"{sum(x[1] for x in values)/3:.4f}"])
  else:doses.append([factor,f'{len(values)}/3','完整验证待完成','完整测试待完成'])
 refs.append(write('stage2_strength_and_main_results.html','同一工作流下选择干预力度',[
 ('目的与固定条件','<p>课程已固定直接三步，从相同原G和DrivoR起点比较λ＝1／1.5／2。修复量与限幅同步缩放；专家、真实数据、A与F/H预算及评价口径相同。λ1重用S1已经完成的相同流程三seed，不重复支付计算。</p>'),
 ('完整成绩',table(['力度λ','完整seed覆盖','验证平均PDMS','测试平均PDMS'],doses)+('<p><b>按完整TUNE三seed均值选择λ＝1.5。</b>测试均值92.4074，较Base90.4793提高1.9281分，训练seed标准差0.0064。三个seed分别92.4048／92.4147／92.4026；代表权重按TUNE选择20261028，不取TEST最高seed。新增训练仅用真实数据，单前视、非CEM，从原G与原生DrivoR独立重建，无历史学习父权重。</p>' if (ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json').exists() else '<p>正式力度只按完整TUNE三seed均值决定；尚未完成的字段不作负结论。所有结果均为单前视、非CEM、仅新增真实数据训练。</p>')),
 ('资产与计算复用','<p>原力度与双倍力度已有实际原G五噪声轨迹和反馈；原库／双倍库抽样重放最大误差为0。双倍最终教师状态由真实轨迹反归一化复用，已知状态回环最大误差1.79e-7。1.5倍没有可直接套用的相同限幅缓存，八个改变的分支实际重新生成并重新评分，Base保持原样复用。</p><details><summary>并发与数值边界</summary><p>1.5倍采集按八片动态领取，16卡、每卡四个独立纯推理进程，CPU评分与输入读取重叠。辅助训练每卡一个进程；后续三个独立评分训练打包为一个三卡任务。原G实际轨迹与辅助预测始终区分，不把预测结果当执行轨迹。</p></details>'+evidence)]))
 a64=RUN/'pair_strengthening/A64_WARM/ACCEPTANCE.json';extra=''
 coverage=RUN/'pair_coverage/MEAN5_OUTSIDE_S0/ACCEPTANCE.json'
 if coverage.exists():
  d=read(coverage);extra+=f"<p>另外完成{d['scenes']}个五码均分失败、但S0不失败场景的互斥覆盖补齐，{d['qualified_S0']}个端点满足S0高质量条件。它们另列，不改变原3,926例S0失败人口。</p>"
 elif (RUN/'pair_coverage/MEAN5_OUTSIDE_S0/CASES.json').exists():extra+='<p>另706例mean(S0—S4)&lt;70、S0≥70的互斥覆盖正在补齐，沿用原24更新预算；不重复优化初始3,926例。</p>'

 if a64.exists():
  d=read(a64);extra+=f"<p>A64_WARM只对初始未合格的{d['attempted']:,}例追加优化，新增{d['new_qualified']}个合格端点；连同复用资产合计{d['total_qualified']:,}个。GPU工作进程墙钟合计约{d['approx_GPU_worker_hours']:.2f}小时，包含等待；不等于纯GPU活跃时间。增量有限，暂不自动扩B／C。</p>"
 orientation=ROOT/'stage3_ablations/SPACE_ORIENTATION/ACCEPTANCE.json'
 if orientation.exists():
  d=read(orientation);content=table(['随机基','评价范围','场景','Base','原空间Oracle','随机空间Oracle'],[[r['rotation'],r['population'],r['scenes'],f"{r['Base_PDMS']:.4f}",f"{r['matched_original_Oracle']:.4f}",f"{r['random_space_Oracle']:.4f}"] for r in d['rows']])
 else:content='<p>已准备同幅度随机48维方向对照及三组固定随机基，依赖主力度冻结；先真实16卡门，再完整验证／测试，不抢在主线之前改变力度。</p>'
 coveragefile=ROOT/'stage3_ablations/EXPERT_COVERAGE/ACCEPTANCE.json'
 if coveragefile.exists():
  q=read(coveragefile);content+='<h3>固定子库的修复覆盖</h3>'+table(['固定专家数','评价范围','Base','子库Oracle','增量'],[[lib['nonBase_experts'],r['population'],f"{r['Base_PDMS']:.4f}",f"{r['Oracle_PDMS']:.4f}",f"{r['delta']:+.4f}"] for lib in q['fixed_subsets'] for r in lib['rows']])+'<p>子库只按TRAIN Oracle选择；这些是离线上限，评分器未重训／重新联合评分，不能当成小库部署成绩或成本。</p><details><summary>逐个去除专家的独有覆盖</summary>'+table(['专家','评价范围','平均上限损失','独有最佳场景'],[[r['expert'],r['population'],f"{r['full_minus_leave_one_out_PDMS']:.5f}",r['strict_unique_best_scenes']] for r in q['leave_one_out']])+'</details>'
 for label,folder in [('同场景配对与跨会话打乱','PAIRING_CONTROL'),('按修复方向分组、随机分组与投影次序','GROUPING_CONTROL')]:
  p=ROOT/f'stage3_ablations/{folder}/ACCEPTANCE.json'
  if p.exists():
   q=read(p);content+='<h3>'+label+'</h3>'+table(['方法','人口','场景','Base','Oracle','强制专家均值变化'],[[r['name'],r['population'],r['scenes'],f"{r['Base_PDMS']:.4f}",f"{r['Oracle_PDMS']:.4f}",f"{r['forced_mean_expert_delta']:+.4f}"] for r in q['rows']])
   if folder=='PAIRING_CONTROL':content+='<p>保持端点边际和实际修复幅度后，正确对应提供更高测试Oracle，支持干净配对的构库价值；强制专家损伤也更大，因此仍不能直接推出在线选择一定更好。</p>'
   if folder=='GROUPING_CONTROL':content+='<p>方向分组优于三组大小匹配随机分组及一个全局方向，支持专家互补分工。先投影再聚类的测试点值高0.0508，TUNE高0.0091；当前中心方向控制不支持宣称“先聚类”更优。这个次序差异远小于配对与分组的差异，不能外推至全部算子族，也不据TEST改选已冻结主流程。</p>'
   stats=ROOT/f'stage3_ablations/{folder}/BEHAVIOR_STATISTICS.json'
   if stats.exists():
    rr=read(stats);content+='<details><summary>会话bootstrap与强制损伤分组</summary>'+table(['人口','锚点减对照','Oracle差','会话bootstrap 95%区间'],[[r['population'],r['other'],f"{r['reference_minus_other_Oracle']:+.4f}",f"[{r['session_bootstrap_95CI'][0]:+.4f}, {r['session_bootstrap_95CI'][1]:+.4f}]"] for r in rr['contrasts']])+'<p>区间按采集会话重采样，描述性、未校正多次比较；不是训练种子波动。完整分数组与强制专家损伤在<code>'+e(stats)+'</code>。</p></details>'
  else:content+='<details><summary>'+label+'：计算中</summary><p>相同1807对端点、共同实际范数和中心方向算子，先工程门，再完整TUNE／TEST五噪声交叉矩阵；尚未形成完整科学结果。</p></details>'
 compression=ROOT/'stage3_ablations/TEACHER_COMPRESSION/ACCEPTANCE.json'
 if compression.exists():
  q=read(compression);content+='<h3>完整GT教师能压缩到多大空间？</h3>'+table(['反事实状态','场景','Base','实际PDMS','增量','保留完整教师增量'],[[r['arm'],r['scenes'],f"{r['Base_PDMS']:.4f}",f"{r['PDMS']:.4f}",f"{r['gain']:+.4f}",f"{100*r['retained_full_teacher_gain']:.2f}%"] for r in q['rows']])+'<p>这是1807个真实TRAIN高质量配对状态的会话留出空间压缩，所有结果属于逐场景特权诊断。统一均值广播保留97.59%完整教师增益；D48直接投影保留69.82%，恢复均值修复范数后回到89.50%。因此损失不能全部解释为低维空间缺少信息。D64恢复范数后为91.61%，存在有限方向余量，但尚无更高普通选择成绩的证据。</p><p>同一个S0状态沿用五噪声：完整教师S0为97.45，五噪声均值88.75，说明逐场景S0优化本身也有噪声迁移损失。不能拿S0近优分数代替稳健教师上限，更不能当普通部署成绩。IL/v2的97.80%来自不同基模、指标与人口，另表报告。</p>'
 reference=ROOT/'stage3_ablations/NATIVE_TRAJECTORY_REFERENCE/ACCEPTANCE.json'
 if reference.exists():
  q=read(reference);content+='<details><summary>同一主库的固定原生实际轨迹参照</summary>'+table(['视角','人口','选择口径','实际PDMS','相对Base'],[[r['view'],r['population'],r['decision'],f"{r['PDMS']:.4f}",f"{r['delta']:+.4f}"] for r in q['rows']])+'<p>全部使用当前1.5倍主库、原生未适配DrivoR，没有训练或新轨迹生成。前视裁剪不是适配后的强前视评分器；四视角也不同于主方法输入。S0口径看九条实际轨迹后固定修法，mean5口径看45条后选择；均不是逐噪声Oracle。它用于补齐库变化后的固定参照，不能把训练选择器与未适配参照之差全部归因于内部表征更优。</p></details>'
 refs.append(write('stage3_representation_ablations.html','前端消融：配对、空间和专家分工',[('研究问题','<p>用真实原动作头回答三个问题：同场景配对是否提供更有效的修法？低维方向是否重要？多个专家是否提供互补覆盖？所有对照固定或匹配实际修复幅度，先检验前端修复能力，不让尚未解决的在线选择混淆判断。</p>'),('当前证据',content+('<p>同样的修复幅度下，原空间测试Oracle为95.9292，三组随机朝向分别92.6457／92.8469／92.5938。原方向提供更强的可选修复能力；同时强制均匀使用原专家平均变化−4.0100，随机组约−0.12至−0.23，说明原方向也更容易造成损伤，仍需选择器。</p>' if orientation.exists() else '')),('普通模型端到端补全',front_end_to_end_section(table,e)),('结论范围','<p>Oracle是先对五噪声求均分、再每场景选一个固定候选的离线诊断。配对／分组控制使用统一中心方向族，与主库六平移两MLP并不完全相同；随机朝向控制没有重新拟合全部算子。因此结果不关闭所有未配对或随机空间方法，也不能宣称有同等幅度的部署收益。</p>'+evidence)]))
 projection=RUN/'projection_retention/v1/ACCEPTANCE.json'
 if projection.exists():
  d=read(projection);extra+=table(['压缩方式','端点数','条件边际收益保留','平均自身ePDMS'],[[r['arm'],r['scenes'],f"{100*r['conditional_marginal_retention']:.2f}%",f"{r['conditional_own_ePDMS_mean']:.4f}"] for r in d['rows']])+ '<p>以上是2386个训练侧特权端点、按会话留出的空间压缩诊断。D48恢复原修复范数后保留97.80%条件边际收益，原始投影保留80.15%；支持先校准物理幅度、保留D48，而非立即扩大维度。固定Base邻居下的条件响应不能相加充当完整政策成绩。</p>'
 krows=[]
 for k in [7,8,9,10]:
  p=RUN/f'library_search/v1/K{k}/BANK_SELECTION_CANONICAL.json';q=read(p) if p.exists() else None;krows.append([k,'已完成' if q else '计算中',f"{q['weighted_conditional_opportunity']:.4f}" if q else '—','1／1.5／2'])
 extra+=table(['专家K','TRAIN会话留出筛选','加权条件机会','冻结后比较力度'],krows)+'<p>筛选覆盖全部3,926个TRAIN S0失败和8,192个正常参考，正常参考按真实人口比例加权。它只是条件机会，不是完整政策Oracle或普通成绩。每个K固定算子后，三档力度采集真实原IL G行为，接续同一直接三步／前视六头流程。完整普通成绩尚未完成。</p>'
 full_libraries=[]
 for k in [7,8,9,10]:
  p=RUN/f'full_feedback/v1/K{k}/MERGED.json'
  if p.exists():
   for item in read(p)['doses']:
    q=read(item['path'])
    for r in q['rows']:full_libraries.append([k,q['dose'],r['population'],r['scenes'],f"{r['Base_ePDMS']:.4f}",f"{r['Oracle_ePDMS']:.4f}",f"{r['delta']:+.4f}"])
 if full_libraries:extra+='<h3>已完成全量真实行为的专家库</h3>'+table(['K','力度','人口','场景','原IL','完整政策Oracle','增量'],[r for r in full_libraries if r[2]=='TEST'])+'<details><summary>训练子集与验证集上限</summary>'+table(['K','力度','人口','场景','原IL','完整政策Oracle','增量'],[r for r in full_libraries if r[2]!='TEST'])+'</details><p>每档力度独立使用K＋1候选，不跨力度合并择优。Oracle通过链式动态规划联合考虑相邻帧EC，每个场景的选择仍固定用于五噪声；它是事后政策上限，不能当部署成绩，也不同于逐场景条件分数独立取最大。</p>'
 extra+='<details><summary>完整政策工程验收与六头适配</summary><p>64例新候选、三力度、五噪声的混合政策与官方聚合核验误差为0；IL辅助副本的单卡和真实16卡更新已通过。评分保留六头，comfort头监督HC；聚合固定采用<a href="https://arxiv.org/html/2601.05083v2">DrivoR论文附录C表10</a>的v2发布权重，不在本批调权重。最终评价仍使用官方所有分项及实际选中政策的跨帧EC。</p></details>'
 first=RUN/'workflow/FIRST_SEED_ACCEPTANCE.json';final=RUN/'workflow/FINAL_ACCEPTANCE.json'
 if not first.exists():
  partial=[]
  for k in [7,8,9,10]:
   p=RUN/f'workflow/PER_K_ACCEPTANCE_K{k}.json'
   if p.exists():partial+=read(p)['models']
  if partial:extra+='<h3>已独立验收的首seed普通配置</h3>'+table(['K','力度','选中轮','完整TRAIN','完整TUNE','完整TEST','TEST相对IL'],[[m['K'],m['dose'],m['epoch'],*[f"{next(r['ePDMS'] for r in m['rows'] if r['main'] and r['population']==pop):.4f}" for pop in ['TRAIN','TUNE','TEST']],f"{next(r['delta'] for r in m['rows'] if r['main'] and r['population']=='TEST'):+.4f}"] for m in partial])+'<p>这是已经完成的部分配置、每配置一个训练种子的结果；其余K和重复仍按计划完成，尚未决定全批主配置，也不按这些早出的TEST值关闭其他配置。</p>'
 if first.exists():
  q=read(first);extra+='<h3>相同工作流的12配置完整评价</h3>'+table(['K','力度','种子','选中轮','完整TRAIN','完整TUNE','完整TEST','TEST相对IL'],[[m['K'],m['dose'],m['seed'],m['epoch'],*[f"{next(r['ePDMS'] for r in m['rows'] if r['main'] and r['population']==pop):.4f}" for pop in ['TRAIN','TUNE','TEST']],f"{next(r['delta'] for r in m['rows'] if r['main'] and r['population']=='TEST'):+.4f}"] for m in q['models']])+'<p>这12组全部使用首种子20261026。复验名单只按TUNE前两配置，以及距最佳不超过0.05分的第三配置确定；不按TEST挑选复验。</p>'
 if final.exists():
  q=read(final);extra+='<h3>重复验证后的正式配置</h3>'+table(['K','力度','TRAIN三seed均值','TUNE三seed均值','TEST三seed均值','TEST seed SD','TEST相对IL'],[[g['K'],g['dose'],*[f"{g['statistics'][p]['mean']:.4f}" for p in ['TRAIN','TUNE','TEST']],f"{g['statistics']['TEST']['training_seed_SD']:.4f}",f"{g['statistics']['TEST']['delta']:+.4f}"] for g in q['groups']])+'<p>按重复后的完整TUNE均值冻结K／力度，代表权重也按TUNE选择。单阶段实际政策按相邻帧重新计算EC，已独立复算。</p>'
 supplementary=RUN/'workflow/SUPPLEMENT_K8_L1_ACCEPTANCE.json'
 if supplementary.exists():
  q=read(supplementary);extra+='<h3>K8／1倍力度：用户指定的完整三种子复验</h3>'+table(['训练seed','TUNE选中轮','TRAIN ePDMS','TUNE ePDMS','TEST ePDMS','TEST相对IL'],[[m['seed'],m['epoch'],*[f"{next(r['ePDMS'] for r in m['rows'] if r['main'] and r['population']==pop):.4f}" for pop in ['TRAIN','TUNE','TEST']],f"{next(r['delta'] for r in m['rows'] if r['main'] and r['population']=='TEST'):+.4f}"] for m in q['models']])+table(['范围','三seed均值','训练seed SD','相对IL Base'],[[pop,f"{r['mean']:.4f}",f"{r['training_seed_SD']:.4f}",f"{r['delta']:+.4f}"] for pop,r in q['statistics'].items()])+'<p>原20261026结果整体复用，另外两seed从同一声明起点独立训练；沿用原冻结实现和预算，全部完整评价。此组由用户在看到首阶段结果后指定补齐，与原TUNE规则生成的两组K10复验区别记录，不按TEST覆盖已冻结主权重。</p>'
 elif (ROOT/'resources/submissions/r075_IL_K8_L1_repeats.json').exists():extra+='<p class="note">按用户要求补齐K8／1倍力度的另外两个训练seed；完整三seed验收及复核完成前，前端端到端消融保持依赖阻塞。</p>'
 official=RUN/'workflow/official_aggregation_replay/ACCEPTANCE.json'
 if official.exists():
  q=read(official);extra+='<details><summary>最终代表模型的完整官方聚合重放</summary><p>不重新生成轨迹，读取实际选中候选的float64状态和完整评分数组，通过原版官方相邻映射、EC聚合及最终分数组合，重放完整TEST、TUNE、TRAIN及五噪声；各场景EC完全相同，分数最大误差低于1e-10。逐噪声CSV及原始文件SHA均已保存。</p><p><code>'+e(official)+'</code></p></details>'
 two=RUN/'navhard_transfer/ACCEPTANCE.json'
 if two.exists():
  q=read(two);extra+=f"<h3>冻结方法的两阶段迁移</h3><p>225组、5912个观测、S0—S4平均ePDMS为<b>{q['ePDMS']:.4f}</b>，原IL为{q['IL_Base_ePDMS']:.4f}，变化{q['delta']:+.4f}。仅前视，按官方reactive traffic及两阶段聚合；没有在navhard上训练或选模。</p>"
 if first.exists():extra=extra.replace('完整普通成绩尚未完成。','完整首种子成绩见下表，重复验收状态另列。')
 refs.append(write('stage4_epdms_transfer.html','IL上的v2迁移：从同场景配对重建专家',[('阶段定位','<p>固定IL → TRAIN失败 → 同场景GT辅助优化 → 配对差分与共享专家 → 继承已经确定的v1训练课程 → 完整单阶段ePDMS与两阶段迁移评价。</p><p><b>v1工作流已冻结，IL正式迁移正在进行。</b>初始配对3,926例已落盘，其中2,369例S0条件高质量端点；它们是逐场景特权反事实，不是普通模型成绩。正式拟合集另纳入A64新增17例，合计2,386例；旧版拟合保持封存，新版按会话留出重新拟合。</p>'+extra),('独立Base与评价范围',table(['评价范围','场景／帧数','IL ePDMS','历史RL','差值'],rows)+'<p>IL基线及验收由另一线程完成，本批只复用。IL单阶段更高，两阶段未显示优势；不能将换基模收益记为本方法贡献。单阶段训练和选模，两阶段仅独立评价。</p>'),('已完成准备与暂缓范围',table(['环节','状态','场景'],status)+'<p>旧版配对包与六个折／全训练拟合共7项继续封存；新版使用完整2,386例端点，继承已定工作流，拟合提案仍须经过真实行为验收。</p>'),('评价与监督','<p>官方完整ePDMS包含跨帧EC。优化检查点按固定IL邻居下、同时计入入边和出边的总体边际收益选择；高质量端点另要求自身条件ePDMS>90。跨噪声固定S0选中的修复，不用迁移结果反选状态。</p><p>网络保留DrivoR六分项头；最终指标仍完整使用官方v2规则。拟合提案必须经过真实行为验收。</p>'+table(['已完成的工程检查','状态'],gates)+evidence)]))
 syn=ROOT/'stage5_synthetic_rl';sg=[];branchrows=[];curverows=[]
 for name in ['PURE_SYN','REAL25_LONG','REAL50_LONG','PURE_SYN_CALIBRATED','PURE_SYN_STATE_CALIBRATED']:
  values=[];updates=0
  for seg in range(12):
   path=syn/f'evaluation/long/{name}/segment{seg:02d}/formal/TUNE/COMPLETE.json'
   if name=='PURE_SYN' and seg==0:path=syn/'evaluation/segment00/formal/TUNE/COMPLETE.json'
   run=syn/f'runs/long/{name}/segment{seg:02d}/COMPLETE.json'
   if name=='PURE_SYN' and seg==0:run=syn/'runs/formal/segment00/COMPLETE.json'
   if run.exists():updates=max(updates,read(run)['completed_updates'])
   if path.exists():
    d=read(path);values.append(d);curverows.append([name,(seg+1)*256,f"{d['PDMS']:.4f}",f"{d['delta']:+.4f}"])
  best=max(values,key=lambda d:d['PDMS']) if values else None
  branchrows.append([name,f'{updates:,}/3,072',f'{len(values)}/12',f"{best['PDMS']:.4f}" if best else '待完整验证',f"{best['delta']:+.4f}" if best else '—'])
 calibration=syn/'resources/CALIBRATION.json';cal=''
 if calibration.exists():
  d=read(calibration);cal=f"<p>真实TRAIN与合成的导航×速度TV为{d['TV_before']:.4f}；纯合成校准组调整同一池内曝光次数后降至{d['TV_after']:.4f}。全部{d['source_count']:,}个唯一来源保留，总曝光{d['total_exposure']:,}不变，每源至少一次；仅使用输入条件，不用PDMS筛样本。</p>"
 statecal=syn/'resources/STATE_CALIBRATION.json'
 if statecal.exists():
  q=read(statecal);cal+=f"<p><b>加速度偏差另行控制：</b>仅校准导航与速度后，加速度分布TV仍为{q['acceleration_TV_after_navspeed_only']:.4f}。新增联合输入校准将导航×速度×加速度TV从{q['joint_TV_before']:.4f}降至{q['joint_TV_after']:.4f}，加速度TV降至{q['acceleration_TV_after']:.4f}；全部来源保留。</p><details><summary>重采样的代价与未消除的差异</summary><p>有效样本量约{q['ESS']:.0f}，单源最多{q['maximum_count']}次曝光，{100*q['unsupported_target_mass']:.3f}%的真实输入条件在当前合成池无支持。它检验已观察到的物理条件偏差，不证明视觉、标注和奖励时域偏差都已排除。</p></details>"
 for label,path in [('原图／奖励／单卡更新',syn/'engineering/DSW_GRPO_GATE.json'),('原图真实16卡',syn/'engineering/RAW16_GATE.json'),('GRPO真实16卡',syn/'engineering/GRPO16_GATE.json'),('全16rank训练指标汇总',syn/'engineering/LONG16_GATE.json'),('来源与物理条件覆盖',syn/'analysis/DATA_DISTRIBUTION_AUDIT.json')]:sg.append([label,read(path)['status'] if path.exists() else '等待前置'])
 budget=syn/'BUDGET_ACCEPTANCE.json'
 if budget.exists():sg.append(['五组足额预算、全部rank及每段首批采样独立复核',read(budget)['status']])
 rlselection=syn/'LONG_BASE_SELECTION.json';rltext='<p>原RL E0 TUNE为94.6955。上表是五组保守续训的独立阶段记录，不是新增临界数据课程的最终选择，也不是TEST成绩。</p>'
 if rlselection.exists():
  q=read(rlselection);b=q['best_non_E0'];rltext=f"<p>五条保守分支的足额预算和60个完整TUNE均已完成。本阶段按验证选择<b>{e(b['name'])}／{b['updates']}更新</b>，TUNE为{b['TUNE']:.4f}，相对起始RL {b['TUNE']-q['original_E0_TUNE']:+.4f}。这是保留的阶段结果；加入临界合成课程后，最终Base须重新比较全部预定检查点。E0不参与续训权重选择，TEST没有参与选择。</p><p>结果限定在本次数据、奖励时域与冻结接口的规划器更新范围。输入分布控制不等于已排除所有视觉或奖励偏差；不将它泛化成合成RL普遍有效或无效。</p>"
 diag=syn/'diagnosis/final_selected/ACCEPTANCE.json'
 if diag.exists():
  q=read(diag);rltext+='<h3>原五组阶段最优：同一真实人口与轨迹的目标拆分</h3>'+table(['评价口径','起始RL','阶段续训后','变化'],[[r['objective'],f"{r['original']:.4f}",f"{r['continued']:.4f}",f"{r['delta']:+.4f}"] for r in q['full_real_TUNE']]);ss=q['synthetic_observed4s_S0'];rltext+=f"<p>原五组阶段所选模型在来源隔离的{q['synthetic_source_held_scenes']}例合成留出S0观测奖励由{ss['original']:.4f}变为{ss['continued']:.4f}（{ss['delta']:+.4f}）。这些诊断不冒充新增临界组最终权重的结果。真实表使用全部17475例五码，不能与合成人口直接相减。</p><p>这个复核区分分数权重和TTC支持的评价影响；没有改变训练奖励的因果干预，不能断言调整奖励即可提分，更不能称已排除全部域偏差。</p>"
 refs.append(write('stage5_synthetic_rl.html','合成RL的足额训练、数据配比与新Base选择',[
 ('临界场景后训练与当前最终选择',critical_section(table,e)),
 ('研究目标与最低预算','<p><b>不以RL自身立即提分为前提。</b>五条分支各至少3,072次更新，约98,304次场景曝光；每256更新保存并完整TUNE评价，五组共60个检查点。最后选最佳非E0版本，继续在该Base上重新构建配对、专家和选择器；E0始终单列，不将它冒充合成续训结果。</p><p>PURE_SYN、25%与50%自然真实回放均从同一原RL起点；纯组首256更新已按同顺序复用。两种输入校准组同起点、同预算。没有恢复用户取消的纯真实续训控制。RL训练任务跨组串行保证最多一个16卡训练节点，评价和IL实验可并行，节点不固定绑定。</p>'),
 ('完整验证学习曲线',table(['训练分支','已完成更新／最低预算','完整TUNE覆盖','当前最高TUNE','相对E0'],branchrows)+rltext+'<details><summary>每256更新的完整TUNE记录</summary>'+table(['训练分支','累计更新','TUNE PDMS','相对E0'],curverows)+'</details>'),
 ('配比与数据偏差控制','<p>合成来自32768个不同真实TRAIN源的代表池，不筛失败；真实回放来自32768个自然TRAIN场景，不按质量重采样。每epoch重新排列，逐batch精确控制25%或50%回放。额外两种校准分别调整导航／速度，以及仍有偏差的加速度覆盖。</p>'+cal+'<details><summary>来源对应与结论边界</summary><p>生成文件名中的父token不必等于当前合成帧的原始token，同父样本的车辆状态不同不能直接判为输入错误。仍按完整来源会话隔离留出数据。此控制覆盖已核查的输入分布差异，不证明所有视觉、标注或奖励时域偏差均已排除。</p></details>'),
 ('原五组的奖励、工程与先导结果','<p>本节仅描述原五组保守续训：保留原GRPO的组8、γ0.6、参考BC0.1与固定起始RL参考，只更新规划器参与部分，视觉、VLM和接口冻结。此范围较窄，结论不覆盖所有参数更新设定。合成奖励采用观测4秒／TTC3.1秒，真实回放采用原生时域，二者均为EP10／TTC5／Comfort2；选模用标准真实PDMS。新增临界课程更新接口并使用5:5:2，配置与结果单列于前文。</p><p>先导256更新中，2048个源隔离合成留出的观测奖励提高5.3412分，真实完整TUNE下降0.2896。这说明目标／域迁移需要检查，不构成足额RL无效结论；短期先纯后混25%的版本仅作先导，正式配比组从E0重建。</p>'+table(['工程核查','状态'],sg)+evidence)]))
 refs.append(write('stage6_repair_after_synthetic_rl.html','合成RL之后：扩充训练集上的修复重建',mixed_sections(table,e)+[('复核入口',evidence)]))
 refs.append(write('stage4b_il_pdms_transfer.html','IL上的v1.1迁移：同基模、同PDMS的干净重建',il_v1_sections(table,e)+[('复核入口',evidence)]))
 refs.append(write('stage8_multi_expert_capacity.html','多专家容量：K16与K32的独立评价',multi_sections(table,e)+[('复核入口',evidence)]))
 atomic(ROOT/'resources/REPORTS_CURRENT.json',dict(time=stamp(),status='B13_CURRENT_EVIDENCE_REPORTS',reports=refs),False)
 print('B13_REPORTS_UPDATED',flush=True)
if __name__=='__main__':main()
