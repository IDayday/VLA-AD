"""Fail-closed final ledger for the currently authorized batch13 scope."""
from b13_common import *

def main():
 check_code()
 from b13_report import main as reports,write,table,e
 def verified(path,status):
  d=read(path);assert d['status']==status,(path,d.get('status'));return d
 strength=ROOT/'stage2_strength/ACCEPTANCE.json';v1=verified(strength,'PASS_B13_CLEAN_MAIN_WORKFLOW_THREE_DOSES_THREE_SEEDS');spec=read(ROOT/'stage1_workflow/WORKFLOW_SPEC.json');assert spec['lambda_fixed']==1.5 and spec['historical_learned_parents_used'] is False
 ilpath=RUN/'workflow/FINAL_ACCEPTANCE.json';verified(ilpath,'PASS_B13_IL_MATCHED_WORKFLOW_REPEATED_FULL_EVALUATION');ilm=verified(RUN/'workflow/MAIN_SELECTION.json','FROZEN_B13_IL_MAIN_WORKFLOW_BY_REPEATED_TUNE');hardpath=RUN/'navhard_transfer/ACCEPTANCE.json';hard=verified(hardpath,'PASS_B13_IL_COMPLETE_FROZEN_METHOD_TWO_STAGE_TRANSFER');replay=RUN/'workflow/official_aggregation_replay/ACCEPTANCE.json';verified(replay,'PASS_B13_IL_FULL_SELECTED_POLICY_STOCK_OFFICIAL_REPLAY')
 verified(RUN/'workflow/SUPPLEMENT_K8_L1_ACCEPTANCE.json','PASS_B13_IL_K8_L1_THREE_SEED_FULL_EVALUATION');verified(RUN/'workflow/SUPPLEMENT_K8_L1_REVIEW.json','PASS_B13_IL_K8_L1_SUPPLEMENT_REVIEWED')
 rlpath=ROOT/'stage5_synthetic_rl/FINAL_BASE_SELECTION_V2.json';rl=verified(rlpath,'FROZEN_B13_EXPANDED_REPAIR_FINAL_BASE_BY_TUNE');critical=ROOT/'stage5_synthetic_rl/posttrain_critical_v1/ACCEPTANCE.json';verified(critical,'PASS_B13_CRITICAL_POSTTRAIN_FULL_CURVE');budget=ROOT/'stage5_synthetic_rl/BUDGET_ACCEPTANCE.json';assert read(budget)['status'].startswith('PASS_')
 mixedpath=ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/workflow/ACCEPTANCE.json';mixed=verified(mixedpath,'PASS_B13_EXPANDED_SYNTHETIC_RL_AND_REPAIR_WORKFLOW');assert mixed['repair_pipeline_uses_actual_seen_SYN_in_all_stages'] and mixed['full_real_TRAIN_TUNE_TEST_and_SYN_separate']
 # A first-wave marker cannot unlock final delivery. The researcher must first
 # review the required training repeats and finish the recorded configurations.
 frontpath=ROOT/'stage3_ablations/end_to_end/FINAL_ACCEPTANCE.json';front=verified(frontpath,'PASS_B13_FRONT_END_REQUIRED_END_TO_END_CONTROLS');assert front['necessary_training_repeats_reviewed'] and front['all_required_repeats_complete'] and front['all_full_TRAIN_TUNE_TEST']
 ilv1path=ROOT/'stage4_il_v1_clean/workflow/FINAL_ACCEPTANCE.json';verified(ilv1path,'PASS_B13_IL_V1_FULL_REPEATED_TRANSFER');ilv1=verified(ROOT/'stage4_il_v1_clean/workflow/MAIN_SELECTION.json','FROZEN_B13_IL_V1_MAIN_BY_REPEATED_TUNE');assert not rl['uses_TEST'] and not ilm['uses_TEST'] and not ilv1['uses_TEST']
 clean_pairs=verified(ROOT/'stage4_il_v1_clean/pairs/FINAL_ACCEPTANCE.json','PASS_B13_CLEAN_IL_PDMS_PAIRING_FULL_WORKFLOW')
 multis=[]
 for branch in ['RL_v1','IL_v2']:
  path=ROOT/f'stage8_multi_experts/{branch}/run_v1/workflow/FINAL_ACCEPTANCE.json';d=verified(path,'PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS');assert d['all_full_TRAIN_TUNE_TEST'];multis.append(ref(path))
  verified(ROOT/f'stage8_multi_experts/{branch}/deployment_v1/ACCEPTANCE.json','PASS_B13_MULTIK_RAW_COST_AND_OUTPUT_PARITY')
 conditional=read(ROOT/'resources/CONDITIONAL_IL_V1_CLOSEOUT.json');assert conditional['status'] in ['PASS_B13_CONDITIONAL_IL_V1_NOT_TRIGGERED','PASS_B13_CONDITIONAL_IL_V1_MULTIK_AND_ABLATIONS_COMPLETE']
 verified(ROOT/'stage8_multi_experts/IL_v2/run_v1/navhard_transfer/ACCEPTANCE.json','PASS_B13_IL_COMPLETE_FROZEN_METHOD_TWO_STAGE_TRANSFER')
 gate=verified(ROOT/'stage4_il_v1_clean/workflow/COMPETITOR_GATE.json','DECIDED_B13_CLEAN_IL_V1_COMPETITOR_GATE')
 assert gate['qualified_92']==(conditional['status']=='PASS_B13_CONDITIONAL_IL_V1_MULTIK_AND_ABLATIONS_COMPLETE')
 if gate['qualified_92']:
  verified(ROOT/'stage8_multi_experts/IL_v1/run_v1/workflow/FINAL_ACCEPTANCE.json','PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS')
  verified(ROOT/'stage9_il_pdms_ablations/FINAL_ACCEPTANCE.json','PASS_B13_IL_V1_FROZEN_K_COMPLETE_ABLATION_PACKAGE')
 performance=verified(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json','PASS_B13_FROZEN_CORE_RAW_PERFORMANCE')
 verified(ROOT/'stage3_selector_control/FINAL_DELIVERY.json','PASS_B13_LIGHT_VS_THREE_STEP_CONTROL_AND_COST')
 verified(ROOT/'stage3c_space_end_to_end/FINAL_ACCEPTANCE.json','PASS_B13_AMBIENT_RANDOM_D64_FULL384_COMPLETE_CHAIN')
 verified(ROOT/'stage3c_space_end_to_end/ALL_THREE_DIMENSION_ORACLE_AUDIT.json','PASS_B13_D48_D64_FULL384_FULL_POPULATION_ORACLE_AUDIT')
 verified(ROOT/'stage3c_space_end_to_end/generalization_audit_v1/COMPLETE.json','PASS_B13_SPACE_PER_CLUSTER_FIT_AND_HELD_DIAGNOSTIC_AUDIT')
 verified(ROOT/'stage3c_space_end_to_end/projection_error_decomposition_v1/COMPLETE.json','PASS_B13_SPACE_ORTHOGONAL_ERROR_DECOMPOSITION')
 verified(ROOT/'stage3d_native_core_space_v1/FINAL_ACCEPTANCE.json','PASS_B13_NATIVE_CORE_SPACE_FULL_END_TO_END_CONTROLS')
 controls=[]
 for name in ['SPACE_ORIENTATION','EXPERT_COVERAGE','TEACHER_COMPRESSION','PAIRING_CONTROL','GROUPING_CONTROL']:
  path=ROOT/f'stage3_ablations/{name}/ACCEPTANCE.json';assert read(path)['status'].startswith('PASS_');controls.append(dict(control=name,source=ref(path)))
 rows=[]
 for pop in ['TRAIN','TUNE','TEST']:
  a=next(r for r in v1['summary'] if r['dose']=='L15' and r['population']==pop);b=ilm['statistics'][pop];c=mixed['statistics'][pop];d=ilv1['statistics'][pop]
  for name,metric,base,score,gain,sd in [('v1／原RL','PDMS',a['PDMS_mean']-a['delta_mean'],a['PDMS_mean'],a['delta_mean'],a['seed_SD']),('v2／原IL','ePDMS',b['Base_ePDMS'],b['mean'],b['delta'],b['training_seed_SD']),('v1／合成RL后','PDMS',c['continued_Base_PDMS'],c['mean'],c['repair_gain'],c['training_seed_SD']),('v1／原IL','PDMS',d['Base_PDMS'],d['mean'],d['delta'],d['training_seed_SD'])]:rows.append([name,pop,metric,f'{base:.4f}',f'{score:.4f}',f'{gain:+.4f}',f'{sd:.4f}'])
 reports();sections=[('正式方法','<p>同场景失败—高质量状态配对 → 配对差分D48与方向分组 → 少量共享修复专家 → 三步辅助行为预测 → 单前视场景与全部候选联合评分 → 从头执行选中的原动作分支。主v1仅真实数据，从声明初始权重重建；不使用CEM、不在线生成九条完整原动作轨迹、不依赖历史探索权重。</p><p>课程与力度由完整TUNE确定。IL/v2继承课程，在自身基模与指标下重建专家，保留既定六个评分分项；单阶段选模，两阶段独立迁移。</p>'),('完整自然人口结果',table(['基模与方法','人口','指标','对应Base','三训练seed均值','相对Base','训练seed SD'],rows)+'<p>三seed均值是独立单模型成绩平均，不是集成。TRAIN为训练回测，TUNE参与选模，TEST历史上反复观察过，不能称全新盲测。单阶段均固定一个场景的专家，再平均S0—S4。</p>'),('前端结构证据','<p>离线Oracle与完整重训选择链路的普通结果分开报告。端到端E1—E4和R6使用各自真实候选反馈、声明初始化和完整评价；随机库保留全部构库seed，必要训练重复经首波证据复核。共同D48随机固定偏置主要与固定偏置参照比较，与混合条件算子的差异单列。不能因学生共同瓶颈遮蔽差异，就宣称某种构库方式彻底无效。</p>'),('合成续训与扩充修复',f"<p>旧五组各足额3072次更新，保留60个完整TUNE结果；新增临界数据后训练完成预定三轮。最终续训Base仅按真实TUNE选择：{e(rl['best_non_E0']['name'])}，{rl['best_non_E0']['updates']}次数据更新。</p><p>该权重实际见过的合成场景与真实TRAIN一同进入GT优化、子空间、专家、辅助模型及选择训练。真实官方PDMS与合成4秒有效观测代理分开报告。没有纯真实等预算续训对照，因此验证互补性，不将变化独归于合成数据。</p>"),('IL迁移与边界',f"<p>IL/v2完成官方全人口聚合重放。冻结方法在225组／5912观测的navhard两阶段迁移：ePDMS {hard['ePDMS']:.4f}，IL Base {hard['IL_Base_ePDMS']:.4f}，变化 {hard['delta']:+.4f}；没有两阶段训练或选模。</p><p>IL/v1从官方IL出发、按官方PDMS重建配对。只保留此前871个同IL／PDMS优化记录，另3666个补优化；旧RL和IL/v2端点均不进入干净拟合。K16/K32另有独立报告；若IL/v1达到竞争门槛，先完成其大K再冻结专家数，消融也单独交付。</p>"),('复查入口','<details><summary>正式验收与阶段报告</summary>'+''.join('<p><code>'+e(path)+'</code></p>' for path in [ROOT/'PLAN.md',strength,ilpath,replay,hardpath,frontpath,rlpath,critical,budget,mixedpath,ilv1path])+'<p>同目录阶段报告提供各项数字与来源。收尾保留节点、启动器及共享队列，本程序不执行资源释放或服务变更。</p></details>')]
 spaces=read(ROOT/'stage3c_space_end_to_end/FINAL_ACCEPTANCE.json')
 space_rows=[[lib['library'],pop,f"{r['Oracle']:.4f}",f"{r['mean']:.4f}",f"{r['delta']:+.4f}"] for lib in spaces['libraries'] for pop,r in lib['statistics'].items()]
 sections.insert(3,('干预空间的完整链路对照',table(['空间／方向','人口','Oracle','普通三seed均值','ΔBase'],space_rows)+'<p>随机朝向与原生D48比较；D64及全384维与同拟合菜单、同配对和规范的匹配D48比较。全维无SVD投影。训练回测、会话留出和测试行为分开；更好的特征拟合不能替代更高PDMS。具体归一化差异、三随机构造、物理384维拟合误差及完整结果见独立空间报告。</p>'))
 artifact=write('stage7_final_summary.html','第十三批：正式工作流、前端证据及迁移',sections,finalizing=True,notice='本报告覆盖的当前授权任务、必要重复、完整评价及独立验收均已完成；条件未触发项目明确记为未执行。节点、启动器及共享队列保留。');atomic(ROOT/'ACCEPTANCE.json',dict(status='PASS_B13_CURRENT_AUTHORIZED_CORE_TRANSFER_AND_SYNTHETIC_DELIVERY',time=stamp(),main_v1=ref(strength),IL_v2=ref(ilpath),official_v2_replay=ref(replay),IL_two_stage=ref(hardpath),front_end_end_to_end=ref(frontpath),final_continued_Base=ref(rlpath),expanded_synthetic_RL_repair=ref(mixedpath),IL_v1=ref(ilv1path),clean_IL_v1_pairing=ref(ROOT/'stage4_il_v1_clean/pairs/FINAL_ACCEPTANCE.json'),multi_expert_comparisons=multis,conditional_IL_v1_closeout=ref(ROOT/'resources/CONDITIONAL_IL_V1_CLOSEOUT.json'),core_controls=controls,space_complete_chain=ref(ROOT/'stage3c_space_end_to_end/FINAL_ACCEPTANCE.json'),core_raw_performance=ref(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json'),offline_logical_cost=ref(ROOT/'stage7_deployment/OFFLINE_LOGICAL_COST_LEDGER.json'),matched_selector_control=ref(ROOT/'stage3_selector_control/FINAL_DELIVERY.json'),large_K_costs=[ref(ROOT/f'stage8_multi_experts/{b}/deployment_v1/ACCEPTANCE.json') for b in ['RL_v1','IL_v2']],large_K_IL_two_stage=ref(ROOT/'stage8_multi_experts/IL_v2/run_v1/navhard_transfer/ACCEPTANCE.json'),report=artifact,TEST_not_a_virgin_benchmark=True,compute_resources_retained=True),True);print('B13_FULL_CURRENT_DELIVERY_ACCEPTED',flush=True)

if __name__=='__main__':main()
