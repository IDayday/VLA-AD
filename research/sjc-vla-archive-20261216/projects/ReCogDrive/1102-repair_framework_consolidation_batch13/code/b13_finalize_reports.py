"""Finalize completed S0/S1/S2/S4/S5 reports without changing any compute task."""
from b13_common import *
from b13_report import write,table,e
import math

POPS=['TRAIN','TUNE','TEST'];SEEDS=[20261026,20261027,20261028]
S8=W/'1028-drivor_trajectory_selection_batch8/stage2'
NAMES=['PURE_SYN','REAL25_LONG','REAL50_LONG','PURE_SYN_CALIBRATED','PURE_SYN_STATE_CALIBRATED']
DEST=ROOT/'report_finalization_v1'
def f(x):return f'{float(x):.4f}'
def signed(x):return f'{float(x):+.4f}'
def detail(title,body):return '<details><summary>'+e(title)+'</summary>'+body+'</details>'
def evidence(paths):
 return detail('复查入口、数据身份与完整SHA256',table(['证据','SHA256'],[[str(Path(p).resolve()),sha(p)] for p in paths])+'<p>路径指向只读证据；本次报告整理没有重新训练或更改评价协议。完整数字复核记录位于 <code>'+e(DEST/'NUMERIC_ACCEPTANCE.json')+'</code>。</p>')
def bounds(metric='PDMS'):
 return '<p>TRAIN为训练侧回测，TUNE用于选模，TEST用于报告观察。TEST已在历史研究中反复使用，不能称全新盲测。单阶段均由S0候选摘要确定一个场景的专家，再将同一选择用于S0—S4；不是逐噪声事后择优。三种子均值为独立单模型成绩平均，±表示训练种子样本标准差，不是集成或置信区间。主指标为真实完整人口平均'+metric+'，不另设安全事件否决门。</p>'
def flow():
 labels=[('原始输入','当前前视、导航及车辆状态'),('冻结驾驶模型','产生384维接口条件'),('八个修复专家＋Base','共同D48内构造九个条件'),('三步辅助行为预测','估计各候选会怎样驾驶'),('前视联合评价','六分项与候选收益比较'),('原动作头执行','仅为选中条件完整生成一次')]
 return '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px;margin:18px 0">'+''.join('<div style="background:#edf4f8;border:1px solid #ccdde7;border-radius:8px;padding:14px"><b>'+str(i+1)+'. '+e(a)+'</b><br><span>'+e(b)+'</span></div>' for i,(a,b) in enumerate(labels))+'</div>'
def curve_svg(series,title,baseline=None):
 points=[p for _,seq,_ in series for p in seq];xmin=0.;xmax=max(x for x,y in points);ys=[y for x,y in points]+([] if baseline is None else [baseline]);low=min(ys)-.12;high=max(ys)+.12;w=900;h=315;L=62;R=25;T=42;B=55
 def X(x):return L+(w-L-R)*x/max(xmax,1)
 def Y(y):return T+(h-T-B)*(high-y)/(high-low)
 s=f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{e(title)}" style="width:100%;background:#f8fbfd;border-radius:8px"><title>{e(title)}</title><text x="{L}" y="25" font-size="16" fill="#23475c">{e(title)}</text>'
 for i in range(5):
  y=low+(high-low)*i/4;py=Y(y);s+=f'<path d="M{L},{py} H{w-R}" stroke="#dce5ec"/><text x="{L-8}" y="{py+4}" text-anchor="end" font-size="11">{y:.2f}</text>'
 if baseline is not None:s+=f'<path d="M{L},{Y(baseline)} H{w-R}" stroke="#525a63" stroke-dasharray="5 4"/><text x="{w-R-5}" y="{Y(baseline)-6}" text-anchor="end" font-size="11">原RL Base {baseline:.4f}</text>'
 for name,seq,color in series:
  s+='<polyline fill="none" stroke="'+color+'" stroke-width="2" points="'+' '.join(f'{X(x):.2f},{Y(y):.2f}' for x,y in seq)+'"/>'
 for i in range(5):
  x=xmax*i/4;s+=f'<text x="{X(x)}" y="{h-B+20}" text-anchor="middle" font-size="11">{x:.0f}</text>'
 s+=f'<text x="{w/2}" y="{h-8}" text-anchor="middle" font-size="12">数据迭代／更新步（各组预算定义见表）</text></svg>'
 return s+'<p style="font-size:13px">'+''.join('<span style="color:'+c+';margin-right:18px">● '+e(n)+'</span>' for n,_,c in series)+'</p>'

def load_inputs():
 d={}
 for key,path,status in [
  ('source',ROOT/'stage0_sources/V1_CORE_SOURCE_AUDIT.json','PASS_B13_V1_CORE_DECLARED_INPUTS'),
  ('splits',ROOT/'stage0_sources/MODEL_AND_DATA_SPLITS.json','PASS_B13_ORDINARY_SESSION_SPLITS'),
  ('initial',ROOT/'stage0_sources/INITIALIZATIONS.json','PASS_B13_DECLARED_MAIN_INITIALIZATIONS'),
  ('course',ROOT/'stage1_workflow/THREE_SEED_ACCEPTANCE.json','PASS_B13_V1_THREE_SEED_REPRODUCIBLE_COURSES'),
  ('strength',ROOT/'stage2_strength/ACCEPTANCE.json','PASS_B13_CLEAN_MAIN_WORKFLOW_THREE_DOSES_THREE_SEEDS'),
  ('v1main',ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json','FROZEN_B13_MAIN_METHOD_BY_FULL_TUNE'),
  ('ilfirst',RUN/'workflow/FIRST_SEED_ACCEPTANCE.json','PASS_B13_IL_ALL12_FIRST_SEED_FULL_DELIVERY'),
  ('il',RUN/'workflow/FINAL_ACCEPTANCE.json','PASS_B13_IL_MATCHED_WORKFLOW_REPEATED_FULL_EVALUATION'),
  ('ilmain',RUN/'workflow/MAIN_SELECTION.json','FROZEN_B13_IL_MAIN_WORKFLOW_BY_REPEATED_TUNE'),
  ('k8',RUN/'workflow/SUPPLEMENT_K8_L1_ACCEPTANCE.json','PASS_B13_IL_K8_L1_THREE_SEED_FULL_EVALUATION'),
  ('official',RUN/'workflow/official_aggregation_replay/ACCEPTANCE.json','PASS_B13_IL_FULL_SELECTED_POLICY_STOCK_OFFICIAL_REPLAY'),
  ('hard',RUN/'navhard_transfer/ACCEPTANCE.json','PASS_B13_IL_COMPLETE_FROZEN_METHOD_TWO_STAGE_TRANSFER'),
  ('rl',ROOT/'stage5_synthetic_rl/FINAL_BASE_SELECTION_V2.json','FROZEN_B13_EXPANDED_REPAIR_FINAL_BASE_BY_TUNE'),
  ('critical',ROOT/'stage5_synthetic_rl/posttrain_critical_v1/ACCEPTANCE.json','PASS_B13_CRITICAL_POSTTRAIN_FULL_CURVE'),
  ('rlbase',ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/base/FULL_EVALUATION_ACCEPTANCE.json','PASS_B13_FINAL_CONTINUED_RL_BASE_ALL_REAL_POPULATIONS')]:
  r=read(path);assert r['status']==status,(path,r.get('status'));d[key]=r
 assert not d['v1main']['TEST_used_to_choose'] and not d['ilmain']['uses_TEST'] and not d['rl']['uses_TEST'];return d

def numeric_audit(d,persist=True):
 import numpy as np
 from b13_v2_policy_math import compose
 meta=read(NV/'resources/DATA.json');checked={};raws={};counts=dict(v1=0,IL=0,RL=0)
 def check_v1(row):
  path=row['source']['path']
  if path in checked:return
  source=read(path);z=np.load(source['result']['path']);pop=row['population'];ids=np.array(meta['indices'][pop]);assert np.array_equal(z['indices'],ids);choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice']);parts=Path(path).parts;name=parts[parts.index('scorers')+1]
  cfg=read(ROOT/('configs/core/'+name+'.json') if name.startswith(('DIRECT3_','TWO_TO_THREE_')) else ROOT/('configs/strength/'+name.removeprefix('MAIN_')+'.json'));data=cfg.get('components_path',str(S8.parent/'analysis/true_feedback/D_C8_original/COMPONENTS.npy'))
  if data not in raws:raws[data]=np.load(data,mmap_mode='r')
  actual=np.asarray(raws[data][ids,choice,:,0],np.float64)*100;err=float(abs(actual-z['selected_per_noise']).max());assert err<1e-5 and abs(float(actual.mean())-row['PDMS'])<1e-7,(name,pop,err,float(actual.mean()),row['PDMS']);checked[path]=dict(metric='PDMS',population=pop,scenes=len(ids),maximum_per_noise_error=err,source=ref(path));counts['v1']+=1
 for r in d['course']['rows']:
  if r['role']=='TUNE_MAIN':check_v1(r)
 for r in d['strength']['results']:check_v1(r)
 models=d['ilfirst']['models']+[m for g in d['il']['groups'] for m in g['models']]+d['k8']['models']
 for model in models:
  cfg=read(model['config']['path']);feedback=read(cfg['feedback']);arrays=feedback['arrays'];terms=np.load(arrays['terms'],mmap_mode='r');edge=np.load(arrays['edge'],mmap_mode='r');prev=np.load(feedback['previous'])
  for r in model['rows']:
   if not r['main'] or r['source']['path'] in checked:continue
   path=r['source']['path'];ev=read(path);z=np.load(ev['result']['path']);ids=np.array(meta['indices'][r['population']]);assert np.array_equal(z['indices'],ids) and np.array_equal(z['scores'].argmax(1),z['choice']);look={int(i):j for j,i in enumerate(ids)};previous=np.array([look.get(int(prev[i]),-1) for i in ids]);actual=compose(terms[ids],edge[ids],previous,z['choice']);err=float(abs(actual-z['selected_per_noise']).max());assert err<1e-10 and abs(float(actual.mean())-r['ePDMS'])<1e-10;checked[path]=dict(metric='ePDMS',population=r['population'],scenes=len(ids),maximum_per_noise_error=err,source=ref(path));counts['IL']+=1
 assert len(d['rl']['rows'])==78 and max(d['rl']['rows'],key=lambda r:(r['TUNE'],-r['updates']))==d['rl']['best_non_E0']
 for r in d['rl']['rows']:
  path=r['evaluation']['path'];ev=read(path);z=np.load(ev['result']['path']);assert len(z['indices'])==17475 and np.array_equal(np.sort(z['indices']),np.sort(meta['indices']['TUNE']));actual=float(z['components'][...,0].mean()*100);assert abs(actual-r['TUNE'])<1e-10;counts['RL']+=1
 for r in d['rlbase']['rows']:
  ev=read(r['source']['path']);z=np.load(ev['result']['path']);assert len(z['indices'])==len(meta['indices'][r['population']]) and abs(float(z['components'][...,0].mean()*100)-r['PDMS'])<1e-10
 for q in d['official']['rows']:assert max(r['maximum_score_error'] for r in q['checks'])==0
 groups=np.load(d['hard']['group_result']['path']);assert groups['selected'].shape==groups['Base'].shape==(5,225);assert abs(float(groups['selected'].mean())-d['hard']['ePDMS'])<1e-9 and abs(float(groups['Base'].mean())-d['hard']['IL_Base_ePDMS'])<1e-9
 for pop in POPS:
  for course in ['DIRECT3','TWO_TO_THREE']:
   rr=[r for r in d['course']['rows'] if r['role']=='TUNE_MAIN' and r['population']==pop and r['course']==course];summary=next(r for r in d['course']['summary'] if r['population']==pop and r['course']==course);values=np.array([r['PDMS'] for r in rr]);assert len(rr)==3 and abs(values.mean()-summary['PDMS_mean'])<1e-10 and abs(values.std(ddof=1)-summary['PDMS_seed_SD'])<1e-10
  for dose in ['L1','L15','L2']:
   rr=[r for r in d['strength']['results'] if r['population']==pop and r['dose']==dose];summary=next(r for r in d['strength']['summary'] if r['population']==pop and r['dose']==dose);values=np.array([r['PDMS'] for r in rr]);assert len(rr)==3 and abs(values.mean()-summary['PDMS_mean'])<1e-10 and abs(values.std(ddof=1)-summary['seed_SD'])<1e-10
 for group in d['il']['groups']+[dict(models=d['k8']['models'],statistics=d['k8']['statistics'])]:
  for pop in POPS:
   values=np.array([next(r['ePDMS'] for r in m['rows'] if r['main'] and r['population']==pop) for m in group['models']]);summary=group['statistics'][pop];assert len(values)==3 and abs(values.mean()-summary['mean'])<1e-10 and abs(values.std(ddof=1)-summary['training_seed_SD'])<1e-10
 if persist:atomic(DEST/'NUMERIC_ACCEPTANCE.json',dict(status='PASS_B13_FIVE_COMPLETED_REPORTS_NUMERIC_RECOMPUTATION',time=stamp(),counts=counts,policy_checks=list(checked.values()),RL_complete_TUNE_checkpoints=78,navhard_groups=225,noises=list(range(5)),read_only_existing_results=True),True)
 return counts

def source_report(d):
 a=d['source'];splits=d['splits'];init=d['initial'];trainable=sum(x['parameters'] for x in init['auxiliary_parameters'] if x['trainable']);paths=[ROOT/'stage0_sources'/x for x in ['V1_CORE_SOURCE_AUDIT.json','V1_REPLAY_GATE.json','INITIALIZATIONS.json','MODEL_AND_DATA_SPLITS.json']]+[ROOT/'stage1_workflow/WORKFLOW_SPEC.json',ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json']
 return [('结论与交付范围','<p><b>主流程已经从声明的基础权重完整重建：</b>同场景配对差分D48／方向八专家，直接三步辅助预测，单前视联合选择，最后只执行一次选中的原动作头。固定力度为1.5；三个独立训练种子的TEST均值为<b>92.4074 PDMS</b>，较Base提高<b>1.9281</b>。</p><p>本报告核对初始化、资产谱系和评价口径；课程与力度结果各有独立报告。核心构库消融、IL/v1.1以及续训后重建分别另文。</p>'),('方法怎样运行',flow()+'<p>辅助模型提供候选行为摘要，不是最终执行轨迹，也不能当作原动作头的去噪前缀复用。评分器联合比较Base与八个修复条件；选定后，原模型从头完成该条件下的五步动作生成。驾驶模型、视觉／VLM及原接口不因本批修复训练而更新。</p>'),('模块起点与训练边界',table(['模块','初始化与来源','允许更新'],[['原驾驶模型G','声明的ReCogDrive-2B-RL检查点，SHA256 '+a['checkpoint']['sha256'][:16]+'…','冻结'],['辅助行为模型A','复制原动作头，噪声适配分支零初始化',f'{trainable:,}个参与前向的参数；原G为独立冻结实例'],['八专家','真实TRAIN的1,807个同场景高质量状态配对；接口后384维、D48、全维方向先聚类','固定共享算子；六个中心方向及两个条件MLP'],['前视评价模块F/H','原生DrivoR发布权重','评分交互与原有六分项头'],['图像／车辆／轨迹编码','相应原生冻结权重；部署只读当前前视','冻结']])+'<p>本批新增训练仅用真实数据。基础权重及公开评分器此前预训练的数据来源没有在本批重新审计；“纯真实”不扩大到这一层含义。八种修复表示可复用修改方式，不预设它们分别对应八种可命名故障。</p>'),('数据、选模与噪声协议',table(['人口','场景','采集会话','作用'],[[pop,splits['populations'][pop]['scenes'],splits['populations'][pop]['sessions'],{'TRAIN':'拟合及训练','TUNE':'力度、课程与权重选择','TEST':'完整评价'}[pop]] for pop in POPS])+table(['训练数据','场景','Base PDMS','Base五噪声均分低于70的比例'],[[k,v['scenes'],f(v['Base_PDMS']),f"{100*v['failure_fraction']:.2f}%"] for k,v in a['source_statistics'].items()])+'<p>A使用固定真实32,768教师子集；F/H使用完整TRAIN 85,813例。三人口按采集会话隔离。配对源覆盖120个会话，完整TRAIN覆盖130个，二者不能混写。</p>'+bounds()),('什么可以复用',table(['资产','说明'],[['输入与真实行为缓存','身份匹配后复用原VLM输入、原G候选轨迹、实际评分和教师最终状态；保留原模型、程序与噪声标识'],['初始化','A与F/H从声明原生权重重新开始；不读取历史探索学习权重'],['历史高分','非CEM历史92.4967包含合成辅助，CEM历史92.6671为扩展参照；不充当本批纯真实主结果']])+evidence(paths))]

def course_report(d):
 rows=[]
 for name in ['DIRECT3','TWO_TO_THREE']:
  rr={r['population']:r for r in d['course']['summary'] if r['course']==name};rows.append([name,*[f(rr[p]['PDMS_mean']) for p in POPS],f(rr['TEST']['PDMS_seed_SD']),signed(rr['TEST']['delta_mean'])])
 indiv=[]
 for name in ['DIRECT3','TWO_TO_THREE']:
  for seed0 in SEEDS:
   rr=[r for r in d['course']['rows'] if r['role']=='TUNE_MAIN' and r['course']==name and r['seed']==seed0];indiv.append([name,seed0,rr[0]['epoch'],*[f(next(r['PDMS'] for r in rr if r['population']==p)) for p in POPS]])
 return [('结论','<p><b>选择直接三步。</b>两课程三种子TEST均值分别为92.3094与92.3017，差值只有0.0077；TUNE均值分别95.7087与95.7019。当前证据没有表明两步预热必不可少，直接三步的工作流更简单。三种子不足以证明所有训练课程等效。</p><p>本比较使用1倍力度；确定课程之后，再以同一流程选择力度，正式主分数见S2。</p>'),('对照只改变什么',table(['课程','第1—2轮','第3—4轮','固定条件'],[['DIRECT3','三步：原五步的2＋2＋1分段','仍为三步','原G起点、32,768教师、4轮曝光、全局batch32、配对数据顺序'],['TWO_TO_THREE','两步：2＋3分段','拆成三步2＋2＋1','同上；两组第3轮均重置优化器']])+'<p>A学习率1e−5，两个两轮区间内余弦调度，端点损失为16倍原G最终去噪状态MSE。A末轮冻结后，F/H分别从原生DrivoR开始，在完整TRAIN训练4轮，使用真实六分项BCE与按真实分差加权的两两排序。完整TUNE在E0—E4中选轮次，TEST不参与。</p>'),('完整结果',table(['课程','TRAIN','TUNE','TEST','TEST seed SD','TEST ΔBase'],rows)+detail('六个单模型及各自验证主轮次',table(['课程','训练seed','F/H主轮次','TRAIN','TUNE','TEST'],indiv))+'<p>首种子两步转三步的92.3408高于直接三步首种子，但三种子均值未保持这一顺序；不能用首个最好观察代替课程结论。</p>'+bounds()),('复现与结论范围','<p>真实16卡检查覆盖全部rank的梯度、权重一致性和实际首批样本；正式训练、完整预测与真实反馈均独立验收。行为拟合损失改善不直接替代PDMS。该判断限定于当前基模、专家库、监督与预算。</p>'+evidence([ROOT/'stage1_workflow/THREE_SEED_ACCEPTANCE.json',ROOT/'stage1_workflow/REAL16_GATE.json',ROOT/'stage1_workflow/PREDICTION_AND_SCORER_GATE.json',ROOT/'stage1_workflow/WORKFLOW_SPEC.json']))]

def strength_report(d):
 rows=[];indiv=[]
 for dose,scale in [('L1',1.),('L15',1.5),('L2',2.)]:
  rr={r['population']:r for r in d['strength']['summary'] if r['dose']==dose};rows.append([scale,*[f(rr[p]['PDMS_mean']) for p in POPS],f(rr['TEST']['seed_SD']),signed(rr['TEST']['delta_mean'])])
  for seed0 in SEEDS:
   rr=[r for r in d['strength']['results'] if r['dose']==dose and r['seed']==seed0];indiv.append([scale,seed0,*[f(next(r['PDMS'] for r in rr if r['population']==p)) for p in POPS]])
 main=d['v1main']['representative'];paths=[ROOT/'stage2_strength/ACCEPTANCE.json',ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json',ROOT/'stage1_workflow/WORKFLOW_SPEC.json',ROOT/'stage2_strength/L15/merged/COMPLETE.json']
 return [('正式主结果','<p><b>同流程比较后，按完整TUNE三种子均值选择1.5倍力度。</b>TEST为<b>92.4074 ± 0.0064 PDMS</b>，Base为90.4793，增益<b>+1.9281</b>。单前视、真实新增训练、非CEM，从明确原生起点重建。</p><p>三种子单模型为92.4048／92.4147／92.4026。代表权重依据TUNE选择20261028，其TEST为92.4026；三种子平均不表示集成，也不选择TEST最高种子。</p>'),('力度的严格定义','<p>在固定八专家原始修复量上，同时对修复量与限幅预算乘λ，比较λ＝1／1.5／2。专家、子空间、直接三步课程、初始化、训练数据与选模规则相同；不会在TEST为每个专家重新搜索力度。</p>'),('三档完整成绩',table(['力度λ','TRAIN','TUNE','TEST','TEST seed SD','TEST ΔBase'],rows)+detail('九个单模型的完整成绩',table(['力度λ','训练seed','TRAIN','TUNE','TEST'],indiv))+'<p>力度并非越大越好。λ2的TUNE高于λ1，但TEST均值更低；正式λ1.5由TUNE选定，未根据这一TEST现象反调配置。</p>'+bounds()),('实际部署的固定流程',flow()+'<p>原G保持冻结，A始终三步2＋2＋1，F/H使用当前前视联合比较九候选，最终原G完整生成一次。辅助结果不作为原G前缀复用。该报告完成方法定型，不替代另文的前端构库消融。</p>'+table(['权重','说明'],[['A',main['auxiliary']['path']],['F/H',main['scorer']['path']],['配置',main['config']['path']]])),('计算复用与数值验收',detail('原G状态与反馈的复用规则','<p>λ1与λ2使用身份匹配的真实原G候选与评分，抽样重放最大误差0。λ2最终教师状态可由实际轨迹反归一化取得，已核验回环最大误差1.79e−7。λ1.5的八个修改分支实际重新生成并评分，Base复用；按16卡、每卡四个独立纯推理进程采集。训练每GPU仅一个进程，独立F/H按卡打包。</p>')+evidence(paths))]

def il_report(d):
 base=[]
 for pop in POPS+['NAVHARD']:
  r=read(IL/f'audit/{pop}/COMPLETE.json');base.append([pop,'225组／5912帧' if pop=='NAVHARD' else r['scenes'],f(r['IL']),f(r['RL']),signed(r['delta'])])
 libraries={}
 for K in [7,8,9,10]:
  for l in range(3):
   p=RUN/f'full_feedback/v1/K{K}/merged/v1/L{l}/COMPLETE.json';info=read(p);libraries[(K,info['dose'])]=info
 first=[]
 for m in d['ilfirst']['models']:
  test=next(r for r in m['rows'] if r['main'] and r['population']=='TEST');oracle=next(r for r in libraries[(m['K'],m['dose'])]['rows'] if r['population']=='TEST');first.append([m['K'],m['dose'],m['epoch'],f(m['TUNE_ePDMS']),f(test['ePDMS']),signed(test['delta']),f(oracle['Oracle_ePDMS'])])
 groups=d['il']['groups']+[dict(K=8,dose=1.,statistics=d['k8']['statistics'],models=d['k8']['models'])];rep=[];individual=[]
 for g in groups:
  s=g['statistics'];rep.append([g['K'],g['dose'],*[f(s[p]['mean']) for p in POPS],f(s['TEST']['training_seed_SD']),signed(s['TEST']['delta'])])
  for m in g['models']:individual.append([g['K'],g['dose'],m['seed'],m['epoch'],*[f(next(r['ePDMS'] for r in m['rows'] if r['main'] and r['population']==p)) for p in POPS]])
 pair=read(RUN/'pairs/FULL_ACCEPTANCE.json');strong=read(RUN/'pair_strengthening/A64_WARM/ACCEPTANCE.json');extra=read(RUN/'pair_coverage/MEAN5_OUTSIDE_S0/ACCEPTANCE.json');h=d['hard'];pathlist=[RUN/'workflow'/x for x in ['FIRST_SEED_ACCEPTANCE.json','FINAL_ACCEPTANCE.json','MAIN_SELECTION.json','SUPPLEMENT_K8_L1_ACCEPTANCE.json','SUPPLEMENT_K8_L1_REVIEW.json']]+[RUN/'workflow/official_aggregation_replay/ACCEPTANCE.json',RUN/'navhard_transfer/ACCEPTANCE.json',RUN/'pairs/FULL_ACCEPTANCE.json',RUN/'pair_strengthening/A64_WARM/ACCEPTANCE.json']
 return [('结论与正式口径','<p><b>相同框架在IL／v2上形成了明确的真实收益。</b>完整TUNE冻结K10／λ1.5，三种子TEST平均<b>90.5778 ePDMS</b>，较IL Base 86.3003提高<b>4.2775</b>。冻结代表模型的两阶段navhard为<b>38.8995</b>，IL Base为26.3478，变化<b>+12.5517</b>。</p><p>K8／λ1与K10／λ1的TEST三种子均值分别90.6576与90.6570，均完整保留。它们在TEST上略高，但完整TUNE均值低于已冻结主配置，未因此替换主权重。本报告仅覆盖IL／v2；IL／v1.1另文。</p>'),('为什么选择IL作为基模',table(['范围','场景／组','IL Base','RL参考Base','IL−RL'],base)+'<p>IL在单阶段更高，因此按用户决定使用IL迁移；两阶段Base并没有IL优势。方法增益一律相对IL Base计算，不能把换基模的收益计入修复贡献。原始Base评价与独立验收来自单独的v2评价任务。</p>'),('同一工作流怎样迁移','<p>IL自己的Base与v2评分重新定义失败，GT辅助优化取得同场景内部反事实，拟合配对差分D48与共享专家，再继承已经确定的直接三步A和前视F/H训练课程。VLM、原接口和最终原G冻结，辅助副本从IL动作头初始化，评价模块从原生DrivoR初始化；不读取RL的内部状态作为IL目标。</p>'+table(['构库阶段','已完成范围','合格端点'],[['初始S0 ePDMS低于70',pair['scenes'],pair['high_quality_S0']],['原失败上A64加强',strong['attempted'],strong['new_qualified']],['正式拟合集','初始与新增端点合并',strong['total_qualified']],['另行覆盖：五噪声失败、S0不失败',extra['scenes'],str(extra['qualified_S0'])+'（单列，未并入正式拟合集）']])+'<p>高质量状态要求实际自身条件ePDMS高于90，优化检查点选择同时计入固定IL邻居下的入边与出边影响。它们是训练侧特权反事实，不是普通模型得分。空间固定D48，K＝7—10，λ＝1／1.5／2；聚类和算子仅TRAIN拟合、按会话留出筛选。</p>'),('所有候选与完整验证规则',table(['K','λ','首seed主轮','TUNE','TEST普通','TEST ΔIL','TEST政策Oracle'],first)+'<p>12组均使用首seed20261026，完整TRAIN／TUNE／TEST均已评价。按首seed完整TUNE前二配置复验；第三距最佳≤0.05才进入。由此得到K10／λ1与λ1.5。用户随后指定K8／λ1另补两个种子，单独标明这一来源，不冒充原规则自动选中。</p>'),('三种子结果与冻结主权重',table(['K','λ','TRAIN均值','TUNE均值','TEST均值','TEST seed SD','TEST ΔIL'],rep)+detail('九个单模型、验证主轮次与完整人口分数',table(['K','λ','训练seed','主轮','TRAIN','TUNE','TEST'],individual))+'<p>主配置按三种子TUNE均值确定；代表权重为K10／λ1.5／20261028，其TEST为90.5632。单次最高TEST观察90.6836来自K10／λ1／20261027，不能替代主配置均值。</p>'+bounds('ePDMS')),('两阶段独立迁移与官方复核',table(['噪声','两阶段ePDMS','第一阶段均分','第二阶段均分'],[[r['noise'],f(r['ePDMS']),f(r['stage_one']),f(r['stage_two'])] for r in h['rows']])+f"<p>225组、5912个观测，S0—S4平均{h['ePDMS']:.4f}。相同场景的专家固定用于五噪声；生成实际选中条件下的原IL轨迹，并用官方reactive traffic及两阶段组聚合计算结果。没有两阶段训练或选模，不将它表述为新增闭环纠偏能力。</p><p>单阶段代表模型的完整TRAIN／TUNE／TEST已用原版相邻映射、EC与最终聚合独立重放，每场景分数最大误差0，EC完全一致。Oracle使用链式动态规划联合考虑相邻帧EC，仍是五噪声固定场景选择上限，与普通模型分开。</p>"),('训练和解释范围','<p>每个学生使用相同32,768真实教师、四轮A训练、完整TRAIN 85,813例四轮F/H训练。网络保留原六分项头，使用实际分项监督和收益排序，v2采用预先固定的分数组合；最终真实评价完整包含v2分项与跨帧EC。没有新增分项头，没有使用SimScale，只有单阶段数据参与训练和选模。</p>'+evidence(pathlist))]

def rl_report(d):
 syn=ROOT/'stage5_synthetic_rl';screen=read(syn/'critical_screen_v1/SELECTION.json');course=read(syn/'posttrain_critical_v1/COURSE.json');old=read(syn/'LONG_BASE_SELECTION.json');best=d['rl']['best_non_E0'];stats=[];series=[];colors=['#1a7194','#c07828','#277f60','#9062b1','#b55265'];curves=[]
 for name,color in zip(NAMES,colors):
  rr=[r for r in old['rows'] if r['name']==name];rr=sorted(rr,key=lambda r:r['updates']);assert len(rr)==12;b=max(rr,key=lambda r:r['TUNE']);stats.append([name,'3,072',len(rr),b['updates'],f(b['TUNE']),signed(b['TUNE']-d['rl']['original_E0_TUNE'])]);series.append((name,[(r['updates'],r['TUNE']) for r in rr],color));curves.extend([[name,r['updates'],f(r['TUNE'])] for r in rr])
 critical=[(r['updates'],r['TUNE']) for r in d['critical']['rows']];cal=read(syn/'resources/CALIBRATION.json');state=read(syn/'resources/STATE_CALIBRATION.json');diag=read(syn/'diagnosis/final_selected/ACCEPTANCE.json');sources=syn/'FINAL_BASE_SELECTION_V2.json';paths=[sources,syn/'BUDGET_ACCEPTANCE.json',syn/'critical_screen_v1/SELECTION.json',syn/'posttrain_critical_v1/COURSE.json',syn/'posttrain_critical_v1/ACCEPTANCE.json',syn/'resources/CALIBRATION.json',syn/'resources/STATE_CALIBRATION.json',syn/'diagnosis/final_selected/ACCEPTANCE.json',ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/base/FULL_EVALUATION_ACCEPTANCE.json']
 return [('结论与独立交付范围','<p><b>合成续训没有在本次测试协议下形成明确的Base提分。</b>五组足额续训和新增临界场景后训练均已完成，共比较78个完整TUNE检查点；最终选择CRITICAL_POSTTRAIN第3,398步。完整TEST为<b>90.4717 PDMS</b>，原RL Base为90.4793，变化<b>−0.0076</b>；这是数值接近，不是严格等效检验。</p><p>本报告到“续训权重与其完整Base评价”为止。该权重上的真实＋实际见过合成失败构库、专家和选择训练属于独立报告，不将后续修复成绩混为RL本身收益。</p>'),('六种续训条件与明确预算',table(['条件','固定条件','说明'],[['前五组：纯SYN／25%真实／50%真实／两种输入校准','原RL起点与固定参考，规划器更新，接口冻结；每组3,072次更新，全局32，每256步完整TUNE','同一来源去重合成池32,768；真实回放为32,768自然TRAIN，旧奖励10:5:2'],['新增临界后训练','真实TRAIN 85,813＋筛选合成6,522，自然合并；原生规划器与接口更新，VLM／参考／eta冻结','学习率1e−5余弦至1e−6；全局64；3轮、4,329数据迭代，实际4,328参数更新，18个完整TUNE']])+'<p>核心损失沿用DiffGRPO：组8、γ0.6、参考行为约束0.1。新增组为强RL后训练调整学习率与预算，不声称严格复刻官方从IL开始的原始RL训练。严格原配方正式组按用户要求取消，工程检查不计作训练结果。没有新增纯真实等预算续训控制。</p>'),('最终选中权重的完整基准',table(['范围','场景','原RL Base','最终续训Base','Δ原Base'],[[r['population'],r['scenes'],f(r['original_RL_PDMS']),f(r['PDMS']),signed(r['delta'])] for r in d['rlbase']['rows']])+f"<p>最终权重仅按真实TUNE从78个续训检查点中选择，TUNE为{best['TUNE']:.4f}；E0始终单列，未冒充续训候选。完整训练子集、验证集及测试集均为五噪声实际轨迹评分，使用该权重自身更新后的接口投影，没有沿用旧384维输入。</p>"+bounds()),('临界数据具体怎样选',table(['原候选池','入选','0／非0翻转','其他非全0且均分低于90','三次全0排除','高均分排除'],[[screen['screened'],screen['selected'],screen['zero_nonzero_flip'],screen['other_nonzero_mean_below90'],screen['all_three_zero_excluded'],screen['other_high_mean_excluded']]])+'<p>用原RL Base在同一合成来源池上运行S0／S1／S2三个动作噪声，不是三个训练种子。翻转组先归档，所有满足条件者均进入，不额外提高其采样权重。新增组按自然场景比例混入完整真实TRAIN。每轮最后17个补齐曝光、每rank RNG、优化器与AMP状态均有记录；一次AMP跳步与数据迭代分开统计。</p>'+curve_svg([('临界场景后训练',critical,'#166c91')],'新增课程：完整真实TUNE学习曲线',d['rl']['original_E0_TUNE'])+detail('18个完整验证点',table(['数据迭代','TUNE PDMS','相对原E0'],[[x,f(y),signed(y-d['rl']['original_E0_TUNE'])] for x,y in critical]))),('前五组的足额曲线',table(['训练分支','更新数','完整TUNE点','阶段最好步','阶段最好TUNE','Δ原E0'],stats)+curve_svg(series,'前五组：完整真实TUNE学习曲线',d['rl']['original_E0_TUNE'])+detail('保留全部60个检查点',table(['分支','累计更新','完整TUNE'],curves))+'<p>原五组阶段最好为REAL50／1,792步，TUNE 94.6112。它不是最终全局所选权重；旧缓存与诊断保留来源标签，不能替代新增临界组结果。</p>'),('数据偏差、奖励与结论边界',table(['已核查因素','处理与结果'],[['代表性与来源','前五组合成池按32,768个不同真实TRAIN源取样，不筛GT优化成功；全量来源保留，TUNE／TEST来源隔离'],['导航／速度输入偏差',f"分布TV {cal['TV_before']:.4f}→{cal['TV_after']:.4f}，总曝光不变"],['加速度偏差',f"联合TV {state['joint_TV_before']:.4f}→{state['joint_TV_after']:.4f}；加速度TV降至{state['acceleration_TV_after']:.4f}"],['仍无支持的输入条件',f"真实条件质量{100*state['unsupported_target_mass']:.3f}%在当前合成池无支持；校准ESS约{state['ESS']:.0f}"],['评分时域','真实最终评价保持官方PDMS；合成仅观测4秒、TTC约3.1秒有效支持，不能冒充完整真实NAVSIM'],['新增组同时改变的因素','临界数据筛选、接口更新、学习率调度与5:5:2奖励同时变化，不能将差异归因于其中一个变量']])+detail('原五组阶段最优的目标失配诊断',table(['同一真实TUNE轨迹的评价口径','原E0','阶段续训后','变化'],[[r['objective'],f(r['original']),f(r['continued']),signed(r['delta'])] for r in diag['full_real_TUNE']])+'<p>旧五组阶段最优在原生10:5:2奖励上升、标准PDMS下降；源隔离2,048例合成留出S0观测奖励也上升。这提示目标与域支持存在差异，不是对新增最终权重的复验，不证明调整奖励一定提分。</p>')+'<p><b>可以支持的结论：</b>在所测试的来源池、合理回放／输入校准及临界后训练预算下，增加合成数据并继续RL没有保证提高真实PDMS。<b>不能支持的结论：</b>所有合成数据或RL续训无效、全部数据偏差已被排除，或本结果可与取消的纯真实等预算控制作因果比较。后续修复工作流的互补性另文评价。</p>'+evidence(paths))]

def validate_html(path):
 from html.parser import HTMLParser
 class Inspect(HTMLParser):
  def __init__(self):super().__init__();self.ids=[];self.anchors=[]
  def handle_starttag(self,tag,attrs):
   a=dict(attrs)
   if 'id' in a:self.ids.append(a['id'])
   if tag=='a' and a.get('href','').startswith('#'):self.anchors.append(a['href'][1:])
 text=Path(path).read_text();x=Inspect();x.feed(text);assert len(x.ids)==len(set(x.ids)) and set(x.anchors)<=set(x.ids);assert '正式定稿' in text and '证据持续更新' not in text and '正在进行' not in text;assert 'download=' not in text and '<script src=' not in text;return dict(unique_ids=True,all_TOC_targets_present=True,self_contained=True,no_download_controls=True)

def main():
 environment('completed_reports_finalization','v2');DEST.mkdir(parents=True,exist_ok=True);d=load_inputs();prior=DEST/'NUMERIC_ACCEPTANCE.json'
 if prior.exists():
  saved=read(prior);assert saved['status']=='PASS_B13_FIVE_COMPLETED_REPORTS_NUMERIC_RECOMPUTATION';assert all(sha(r['source']['path'])==r['source']['sha256'] for r in saved['policy_checks']);assert numeric_audit(d,persist=False)==saved['counts']
 else:numeric_audit(d)
 snapshot=DEST/'PLAN_SNAPSHOT.md'
 if not snapshot.exists():snapshot.write_text((ROOT/'PLAN.md').read_text())
 definitions=[('stage0_sources_and_protocol.html','主流程的来源、初始化与评价协议',source_report),('stage1_reproducible_workflow.html','训练课程：直接三步与两步转三步',course_report),('stage2_strength_and_main_results.html','力度选择与可复现正式主结果',strength_report),('stage4_epdms_transfer.html','IL／NAVSIM v2：完整方法迁移与评价',il_report),('stage5_synthetic_rl.html','合成RL续训：足额训练、选模与最终Base评价',rl_report)];registry=ROOT/'resources/REPORT_FINALIZATION.json';record=read(registry) if registry.exists() else dict(finalized_files={});code=[ref(Path(__file__).resolve()),ref(Path(__file__).parent/'b13_report.py')]
 for name,title,builder in definitions:
  command='python -B '+str(Path(__file__).parent/'b13_verify_final_reports.py');sections=builder(d);sections.append(('定稿与复核记录','<p>本报告所覆盖实验已完成独立验收。TRAIN、TUNE与TEST口径以及特权／普通结果已区分；未包含其他仍在计算阶段的结论。</p><p>只读复核命令（不训练、不改报告或队列）：</p><pre><code>'+e(command)+'</code></pre><p>数字复核：<code>'+e(DEST/'NUMERIC_ACCEPTANCE.json')+'</code>；计划快照：<code>'+e(snapshot)+'</code>。</p>'));artifact=write(name,title,sections,finalizing=True,notice='本阶段已完成并验收。其他实验、IL／v1.1和续训后修复重建分别独立成篇。');html_checks=validate_html(artifact['path']);record['finalized_files'][name]=dict(status='FINALIZED_COMPLETED_STAGE',time=stamp(),artifact=artifact,code=code,plan_snapshot=ref(snapshot),numeric_acceptance=ref(DEST/'NUMERIC_ACCEPTANCE.json'),HTML_validation=html_checks);record.update(status='FINALIZING_COMPLETED_STAGES',time=stamp());atomic(registry,record);print('REPORT_FINALIZED',name,artifact['sha256'],flush=True)
 record.update(status='PASS_B13_FIVE_COMPLETED_STAGE_REPORTS_FINALIZED',time=stamp(),does_not_claim_whole_batch_complete=True,IL_v1_independent_report='stage4b_il_pdms_transfer.html',continued_RL_repair_independent_report='stage6_repair_after_synthetic_rl.html');atomic(registry,record);revision=DEST/('DELIVERY_'+str(time.time_ns())+'.json');atomic(revision,dict(status='PASS_B13_FIVE_COMPLETED_REPORTS_FINAL_DELIVERY',time=stamp(),reports=[r['artifact'] for r in record['finalized_files'].values()],registry=ref(registry),numeric=ref(DEST/'NUMERIC_ACCEPTANCE.json'),remaining_compute_unchanged=True,whole_batch_not_closed=True),True);print('FIVE_REPORTS_FINALIZED_WITH_INDEPENDENT_NUMERIC_AUDIT',flush=True)

if __name__=='__main__':main()
