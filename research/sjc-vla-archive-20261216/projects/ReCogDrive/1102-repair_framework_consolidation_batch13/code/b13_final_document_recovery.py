"""Rebuild Batch13 deliverables after all current compute, from accepted data.

Never rewrites scientific receipts.  Old HTML hashes are preserved in a separate
replacement ledger; finalized document registries point to the rebuilt files.
"""
from b13_common import *
import argparse,shutil
from b13_report import write,table,e
from b13_finalize_reports import validate_html,f,signed,detail,bounds,flow

DEST=ROOT/'report_rebuild_final_v2'


def summary_sections():
    v1=read(ROOT/'stage2_strength/ACCEPTANCE.json');v2=read(RUN/'workflow/MAIN_SELECTION.json')
    il1=read(ROOT/'stage4_il_v1_clean/workflow/MAIN_SELECTION.json')
    mixed=read(ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/workflow/ACCEPTANCE.json')
    grid=read(ROOT/'stage4_il_v1_clean/workflow/USER_GRID_FINAL_ACCEPTANCE.json')
    rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        a=next(r for r in v1['summary'] if r['dose']=='L15' and r['population']==pop)
        b=v2['statistics'][pop];c=il1['statistics'][pop];d=mixed['statistics'][pop]
        rows += [
            ['原RL／v1.1',pop,'PDMS',f(a['PDMS_mean']-a['delta_mean']),f(a['PDMS_mean']),signed(a['delta_mean']),f(a['seed_SD'])],
            ['原IL／v2',pop,'ePDMS',f(b['Base_ePDMS']),f(b['mean']),signed(b['delta']),f(b['training_seed_SD'])],
            ['原IL／v1.1',pop,'PDMS',f(c['Base_PDMS']),f(c['mean']),signed(c['delta']),f(c['training_seed_SD'])],
            ['合成RL续训后／v1.1',pop,'PDMS',f(d['continued_Base_PDMS']),f(d['mean']),signed(d['repair_gain']),f(d['training_seed_SD'])]]
    hard=read(RUN/'navhard_transfer/ACCEPTANCE.json')
    cost=read(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json');cost_rows=[];components=[]
    for r in cost['records']:
        cost_rows.append([r['name'],f(r['latency_ms']['P50']),f(r['latency_ms']['P95']),signed(r['additional_P50_ms']),f(r['P50_factor_vs_Base']),f(r['peak_allocated_GiB']),f(r['peak_reserved_GiB']),f(r['overlap_ms']['P50'])])
        for key,value in r['components'].items():components.append([r['name'],key,f(value['P50']),f(value['P95']),f(value['median_percent'])+'%'])
    logical_path=ROOT/'stage7_deployment/OFFLINE_LOGICAL_COST_LEDGER.json';logical=read(logical_path)
    assert logical['status']=='AUDITED_B13_CORE_LOGICAL_COST_AND_REUSE_BOUNDARIES'
    by_stage={r['stage']:r for r in logical['records']}
    counts=table(['步骤','规模及边界'],[
        ['基础权重','复用官方RL及DrivoR/DINO资产；不把它们的预训练成本说成零'],
        ['配对与构库','复用已验收1807个TRAIN端点及原生D48/K8库；历史全部优化的活跃GPU小时未完整留存，不补造估计'],
        ['原动作头反馈',f'TRAIN逻辑轨迹{by_stage["native G feedback"]["logical_training_trajectories"]:,}；TUNE {by_stage["native G feedback"]["complete_TUNE_trajectories"]:,}；TEST {by_stage["native G feedback"]["complete_TEST_trajectories"]:,}，后两者不是训练数据'],
        ['单种子辅助模型',f'32768场景×9候选×4轮；{by_stage["auxiliary model"]["optimizer_updates_per_seed"]}次更新，{by_stage["auxiliary model"]["training_candidate_exposures"]:,}次候选曝光'],
        ['单种子评分适配',f'完整TRAIN×9候选×4轮，{by_stage["score adaptation"]["training_candidate_exposures"]:,}次候选曝光；视觉特征冻结复用'],
        ['在线执行','三步辅助联合比较九候选，只为选中分支执行原G五步；三训练种子是复验，不是在线集成']])
    pages=[
        ('stage0_sources_and_protocol.html','来源与完整工作流'),('stage1_reproducible_workflow.html','直接三步与两步转三步'),
        ('stage2_strength_and_main_results.html','三档力度与正式主结果'),('stage3_representation_ablations.html','配对、分组与算子消融'),
        ('stage3b_selection_bridge.html','轻量读出与三步辅助'),('stage3c_space_end_to_end.html','旧E1配方的空间探索'),
        ('stage3d_native_core_space.html','直接对比正式核心的空间消融'),('stage4_epdms_transfer.html','IL／v2完整方法迁移'),
        ('stage4b_il_pdms_transfer.html','干净IL／v1.1重建'),('stage5_synthetic_rl.html','合成RL续训本身'),
        ('stage6_repair_after_synthetic_rl.html','合成续训后扩充工作流'),('stage8_multi_expert_capacity.html','多专家完整评价、成本与迁移')]
    pages.append(('stage7_deployment_cost.html','正式核心的原图部署性能'))
    report_paths=[W/'doc/work-output'/ROOT.name/name for name,_ in pages]
    return [
        ('正式方法与主要结论','<p><b>核心方法已从声明初始化完整重建。</b>同场景高质量内部反事实提炼共同D48和少量共享专家，三步辅助预测候选行为，当前单前视联合评分，最后只执行一次选中条件的原动作头。原RL／v1.1正式三seed TEST为<b>92.4074 PDMS</b>，Base为90.4793，增益<b>+1.9281</b>。</p>'
            +flow()+'<p>论文主配方不使用CEM、不在线完整生成九条原轨迹、不依赖无法复现的历史探索中间权重。辅助行为预测不作为原动作头前缀复用。方法核心是配对表征修复与共享专家，基于DrivoR的选择模块负责兑现其能力。</p>'),
        ('四条完整工作流',table(['工作流','人口','指标','自身Base','三seed均值','Δ自身Base','seed SD'],rows)
            +'<p>IL／v2主配置为完整TUNE选出的K10／λ1.5，统一代表为20261028／E4；单阶段TEST90.5632，两阶段38.8995和最终HUGSIM均用该权重。K8与K10内TEST最高seed27保留为补充。</p>'
            +f'<p>干净IL／v1.1全部候选最高普通观察为{grid["best_TEST"]:.4f}；是否触发92以上端到端消融：{"是，另文交付" if grid["best_TEST"]>92. else "否，按条件不执行"}。不因这次扩展改变已冻结原RL核心报告。</p>'+bounds('对应指标，各行分别计算')),
        ('前端证据支持到哪里','<p>随机方向与正式方法的差距说明有效干预结构有价值；正确配对、方向分组与条件算子的普通收益需按具体匹配对照解释。正式D48与D64差别未明确，全384略低但仍有真实增益，不能据此否定所有全维方案。旧E1使用不同归一化与筛选配方，独立保留，不替代正式核心基准。</p><p>大K可以提高部分库的上限及普通最高观察，但同时改变了简化组内选择流程，不把全部提升仅归因于专家数量。完整上限、普通均分、最高观察和三seed结果分别报告。</p>'),
        ('指标迁移与合成扩展',f'<p>冻结IL／v2验证代表的navhard两阶段迁移为<b>{hard["ePDMS"]:.4f}</b>，IL Base {hard["IL_Base_ePDMS"]:.4f}，变化{hard["delta"]:+.4f}，225组、5912观测、五噪声。没有两阶段训练或选模。</p><p>合成RL给出了足额曲线和真实完整TUNE选模；最终权重实际见过的6522个合成场景与真实TRAIN一起参与重建。完整扩充修复仍提高其自身Base，但未超过原RL纯真实核心。真实官方PDMS与合成有效观测4秒代理分开，不包装成合成数据稳定提分的因果证据。</p><p>HUGSIM为独立报告：冻结RL核心和IL／v2验证代表，两套控制口径分别完成真实闭环迁移；HD-score不能与本表PDMS／ePDMS比较。</p>'),
        ('原图端到端参考成本',table(['策略','P50 ms','P95 ms','额外P50 ms','相对Base倍数','峰值分配GiB','峰值预留GiB','重叠P50 ms'],cost_rows)
            +detail('各分段时延和占比',table(['策略','环节','P50 ms','P95 ms','中位占比'],components))
            +detail('离线标签、训练曝光与成本边界',counts+'<p>逻辑轨迹和候选曝光不是实际GPU小时，不能忽略合批、缓存与并发差异。身份相同的反馈可以复用，但不能因此把方法所需标签数写成零；未完整记录的历史总算力明确保留这一限制。多专家提前准备的额外实际成本另见独立报告。</p><p><code>'+e(logical_path)+'</code></p>')
            +'<p>PPU-ZW810E同型号单卡，128个代表性原图场景、batch1、32次暖机、五次重复。计入图像预处理、ReCogDrive视觉与VLM、额外前视视觉、专家构造、三步辅助、全部候选联合评分和最终原动作头。磁盘预取、并行重叠与未归因时间分别保留；分段中位数不能相加代替端到端。主要时间仍在原视觉、VLM和最终动作生成，不是选专家的小型评分头。该数字是研究设备参考，不是车端承诺。</p>'),
        ('分阶段报告与证据',table(['报告','位置'],[[title,str(path)] for (_,title),path in zip(pages,report_paths)])
            +'<p>数据、代码、原始结果、独立验收与完整配置继续保留。doc误删后的报告重建只更新文档与恢复登记，不修改模型、候选、原始得分或已冻结科学验收。旧SHA和新报告的映射见report_rebuild_final_v2。</p><p>结束后保留节点、常驻启动器和共享队列，不主动释放资源或更改公共环境。</p>')]


def mixed_sections():
    from b13_report_extensions import mixed_sections as builder
    value=read(ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/workflow/ACCEPTANCE.json');test=value['statistics']['TEST']
    sections=[('结论',f'<p>从最终合成RL续训Base出发，将真实TRAIN与该权重实际见过的6522个合成场景一同用于配对、空间、专家、辅助模型与选择训练。三个独立模型TEST均值<b>{test["mean"]:.4f} PDMS</b>，相对自身续训Base提高<b>{test["repair_gain"]:+.4f}</b>，训练seed标准差{test["training_seed_SD"]:.4f}。</p><p>完整扩充方法仍有增益，但未超过原RL纯真实正式核心92.4074。没有等预算纯真实RL续训对照，不能将差距单独归因于合成数据。</p>')]
    for title,body in builder(table,e):
        body=body.replace('继续完成其上的扩充数据修复与互补性评价，即使该Base低于原E0也不取消。','其上的扩充数据修复与完整互补性评价已经完成；没有因该Base低于原E0而取消。')
        sections.append(('最终Base与完整评价' if title=='最终Base与进度' else title,body))
    sections.append(('独立复核与来源',detail('逐模型、逐人口与训练曝光核查',table(['模型','TRAIN','TUNE','TEST','合成代理'],[[m['name'],*[f(m['results'][p]['PDMS']) for p in ['TRAIN','TUNE','TEST','SYN_TRAIN']]] for m in value['models']])+'<p><code>'+e(ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/workflow/FINAL_NUMERIC_AUDIT.json')+'</code></p>')+bounds()))
    return sections


def deployment_sections():
    from b13_deployment_summary import chart
    source=ROOT/'stage7_deployment/CORE_ACCEPTANCE.json';done=read(source);records=done['records']
    assert done['status']=='PASS_B13_FROZEN_CORE_RAW_PERFORMANCE' and done['no_cached_features_in_timed_forward']
    rows=[];parts=[];parity=[]
    names=dict(preprocessing='图像与车辆状态预处理',input_transfer='输入传输',recogdrive_visual='ReCogDrive视觉',
        recogdrive_language='VLM语言处理与接口',drivor_visual='DrivoR前视视觉',expert_construction='专家修复构造',
        candidate_behavior='三步辅助行为预测',joint_scoring='九候选联合评分',final_action='选中原动作头完整生成',output_transfer='输出传输')
    for r in records:
        rows.append([r['name'],f(r['latency_ms']['P50']),f(r['latency_ms']['P95']),signed(r['additional_P50_ms']),f(r['P50_factor_vs_Base']),f(r['peak_allocated_GiB']),f(r['peak_reserved_GiB'])])
        parts.append('<h3>'+e(r['name'])+'</h3>'+table(['部分','P50 ms','P95 ms','每次总时延占比中位数'],[[names[k],f(v['P50']),f(v['P95']),f(v['median_percent'])+'%'] for k,v in r['components'].items()])
            +table(['并行重叠P50 ms','辅助结束后等待场景P50 ms','未归因P50 ms','磁盘读取P50 ms','预取等待P50 ms'],[[f(r[k]['P50']) for k in ['overlap_ms','wait_for_scene_after_auxiliary_ms','unattributed_ms','storage_read_ms','input_prefetch_wait_ms']]]))
        parity.append([r['name'],f"{r['maximum_true_PDMS_difference']:.8f}",'选择一致；轨迹<0.0002；真实PDMS<0.001'])
    return [
        ('范围与主结论','<p>正式单前视方法在同型号单卡的原图端到端参考P50为<b>549.93 ms</b>，Base为483.85 ms，增加约66.08 ms、1.137倍。主要关键路径仍在原视觉、VLM和最终动作生成。</p><p>使用完整TUNE选定的原生D48/K8/λ1.5、20261028代表权重；训练种子均值92.4074是质量指标，不能把它当多模型集成，也不把本页时延当三个权重的平均。</p>'),
        ('怎样计时','<p>PPU-ZW810E单卡、batch1，相同128个分层原图场景、32次暖机、五次重复。计时从前视JPEG和车辆状态可用开始，重新解码、预处理、视觉与VLM前向、原生修复、全部候选三步行为、联合评分和选中原G五步输出。模型启动不计入请求时延，磁盘读取与预取等待单列；推理函数不接收缓存视觉特征、真实候选轨迹或真实评分。</p>'),
        ('端到端参考结果',table(['策略','P50 ms','P95 ms','额外P50 ms','相对Base倍数','峰值分配GiB','峰值预留GiB'],rows)+chart(records)
            +'<p>原图、视觉、状态和每场景只需一次的计算共享；允许九候选合批与可验证的流水重叠。只汇报已通过输出核对的实现，不宣称极致最优或车端实测。</p>'),
        ('分段与并行关键路径',''.join(parts)+'<p>视觉事件包含在VLM区间内，语言段以二者差值单独表示；并行重叠通过每次请求的时间区间并集计算。各部分P50、P95和占比不能直接相加代替总时延。评分视觉与原VLM／辅助行为有重叠，等待项检查它是否真正延长关键路径。</p>'),
        ('输出与评分一致性',table(['策略','最大逐例真实PDMS差','精度门'],parity)
            +'<p>先核对原图产生的原始表征、修复量、选择、轨迹与真实评分，再核对正式重复中的输出。代理仅提供候选行为信息，选中后原动作头从头执行；不将代理结果当原动作头前缀。128例的一致性验收不替代完整TEST质量评价。</p>'
            +detail('来源与硬件记录',''.join('<p><code>'+e(r['source']['path'])+'</code>；'+e(r['hardware']['device'])+'；'+e(r['hardware']['pod'])+'</p>' for r in records)+'<p><code>'+e(source)+'</code></p><p><code>'+e(ROOT/'stage7_deployment/PROTOCOL.json')+'</code></p>'))]


def render():
    from b13_current_delivery import inspect,preparation_cost
    scope=inspect(strict=True);DEST.mkdir(parents=True,exist_ok=True)
    atomic(ROOT/'resources/CURRENT_COMPUTE_SCOPE_AUDIT.json',scope)
    if not (ROOT/'resources/K32_A_PREPARATION_EXTRA_COST_FINAL.json').exists():preparation_cost()
    if not (ROOT/'resources/FINAL_IL_V1_SESSION_AND_SCORE_BAND_STATS.json').exists():
        from b13_final_il_statistics import main as final_statistics
        final_statistics()
    # Preserve both historical registries before changing any document identity.
    registries={}
    for filename in ['REPORT_FINALIZATION.json','REPORT_FINALIZATION_EXTENSIONS.json']:
        path=ROOT/'resources'/filename;registries[filename]=read(path)
        backup=DEST/('BEFORE_'+filename)
        if not backup.exists():shutil.copy2(path,backup)
    import b13_finalize_reports as primary
    import b13_latest_report_sections as latest
    inputs=primary.load_inputs();counts=primary.numeric_audit(inputs,persist=False)
    atomic(DEST/'PRIMARY_NUMERIC_RECHECK.json',dict(status='PASS_FINAL_DOCUMENT_REBUILD_PRIMARY_NUMERIC_RECHECK',time=stamp(),counts=counts,no_models_changed=True))
    definitions=[
        ('stage0_sources_and_protocol.html','主方法的来源、初始化与完整工作流',lambda:primary.source_report(inputs)),
        ('stage1_reproducible_workflow.html','训练课程：直接三步与两步转三步',lambda:primary.course_report(inputs)),
        ('stage2_strength_and_main_results.html','干预力度与正式核心结果',lambda:primary.strength_report(inputs)),
        ('stage4_epdms_transfer.html','IL／v2：完整方法迁移与独立两阶段评价',lambda:primary.il_report(inputs)),
        ('stage5_synthetic_rl.html','合成RL续训：预算、验证选模与最终Base',lambda:primary.rl_report(inputs)),
        ('stage3_representation_ablations.html','前端消融：配对、分组、方向与算子',latest.front_end),
        ('stage3b_selection_bridge.html','选择桥梁：轻量读出与三步辅助',latest.selection_bridge),
        ('stage3c_space_end_to_end.html','旧E1配方：空间与随机朝向的辅助证据',latest.legacy_space),
        ('stage3d_native_core_space.html','正式核心空间消融：D64、全维和独立随机偏置',latest.native_space),
        ('stage4b_il_pdms_transfer.html','IL／v1.1：干净配对与完整重建',latest.il_v1),
        ('stage6_repair_after_synthetic_rl.html','合成RL后重建：扩充数据上的修复收益',mixed_sections),
        ('stage8_multi_expert_capacity.html','多专家：完整比较、最高观察及部署与迁移',latest.multi),
        ('stage7_deployment_cost.html','正式核心：原图端到端参考性能',deployment_sections),
        ('stage7_final_summary.html','第十三批：正式工作流、前端证据与方法迁移',summary_sections)]
    changes=[]
    for filename,title,builder in definitions:
        sections=builder();assert sections and all(len(row)==2 for row in sections)
        sections.append(('文档恢复说明','<details><summary>重建来源与历史版本</summary><p>用户确认原doc目录曾误删。本页从已验收的配置、结果、普通选择和独立验收重写；没有重新训练、修改得分或改写历史选模。已冻结科学验收中的旧HTML引用仍作为历史记录保留，旧新报告SHA对应单独登记。</p><p>当前IL／v2主要汇报为完整TUNE的K10／λ1.5、20261028／E4；K8及K10内TEST最高seed27属于补充。旧E1不替代原生核心。</p></details>'))
        old=[];original_record={}
        for name,registry in registries.items():
            item=registry.get('finalized_files',{}).get(filename)
            if item:
                old.append(dict(registry=name,artifact=item['artifact']));original_record=item
        if filename=='stage7_deployment_cost.html' and not old:
            legacy=ROOT/'stage7_deployment/CORE_ACCEPTANCE.json'
            old.append(dict(registry='immutable_scientific_report_reference',artifact=read(legacy)['report'],source=ref(legacy)))
            original_record=dict(source=ref(legacy))
        artifact=write(filename,title,sections,finalizing=True,notice='本页覆盖的计算与独立验收已完成；文档根据最终汇报身份重新整理，旧实验与旧报告版本保留。')
        validation=validate_html(artifact['path'])
        record=dict(original_record,artifact=artifact,document_rebuilt=True,previous_artifacts=old,
            current_compute_scope=ref(ROOT/'resources/CURRENT_COMPUTE_SCOPE_AUDIT.json'),rebuild_code=ref(Path(__file__).resolve()),HTML_validation=validation)
        registry_name='REPORT_FINALIZATION.json' if filename in [d[0] for d in definitions[:5]] else 'REPORT_FINALIZATION_EXTENSIONS.json'
        registries[registry_name]['finalized_files'][filename]=record
        changes.append(dict(name=filename,previous=old,replacement=artifact,scientific_receipts_unchanged=True,HTML_validation=validation))
        atomic(DEST/'REPORT_REBUILD_PROGRESS.json',dict(status='DOCUMENT_REBUILD_IN_PROGRESS',time=stamp(),reports=changes))
    for name,registry in registries.items():
        registry.update(status='PASS_B13_FINAL_USER_SCOPE_DOCUMENTS_REBUILT',time=stamp(),rebuild_ledger=str(DEST/'REPORT_REPLACEMENT_LEDGER.json'))
        atomic(ROOT/'resources'/name,registry)
    atomic(DEST/'REPORT_REPLACEMENT_LEDGER.json',dict(status='PASS_B13_ALL_CURRENT_REPORTS_REBUILT',time=stamp(),reports=changes,
        scientific_receipts_unchanged=True,all_computations_precede_rendering=True,current_scope=ref(ROOT/'resources/CURRENT_COMPUTE_SCOPE_AUDIT.json')),True)
    print('FINAL_BATCH13_DOCUMENTS_REBUILT',len(changes),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['render']);args=parser.parse_args();render()
