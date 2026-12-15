"""Add scientifically accepted six-way native comparison to the same report."""
from native_common_v1 import *
import html,base64
def table(headers,rows):
    left={j for j,h in enumerate(headers) if h in {'数据','实际数据配比','原IL五噪声质量组','合成监督核查','结果','任务类别'}}
    return '<div class="scroll"><table><thead><tr>'+''.join(('<th class="left">' if j in left else '<th>')+html.escape(str(x))+'</th>' for j,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<td class="left">' if j in left else '<td>')+html.escape(str(x))+'</td>' for j,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def main():
    setup('native_report');import numpy as np,matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    roles=read(ROOT/'resources/NATIVE_FAMILY_ROLES_V1.json');assert roles['no_TEST_files_read'];primary={r['representative'] for r in roles['families']};summaries=[read(ROOT/f'acceptance/{name}_FULL_ACCEPTANCE_V1.json') for name in ['S219','S220','S221','S222','S223','S224','S221_S10','S222_H25']]
    assert all(d['status']=='PASS_NATIVE_UPDATED_MODEL_FULL_TRAIN_TUNE_TEST' for d in summaries)
    assert sha(ROOT/'code/native_core_quality_alignment_v1.py')=='7d83142113c7443a8aa5284b0824aad6133805b906af30de6a9a37cc31b20b52'
    from native_core_quality_alignment_v1 import main as align_core_groups
    align_core_groups();alignment=read(ROOT/'analysis/CORE_QUALITY_GROUP_ALIGNMENT_V1.json')
    aligned={(r['experiment'],r['population']):r['groups'] for r in alignment['rows']}
    names={'HARD_REPLAY':'Hard + replay','REAL_NATURAL':'Natural real','REAL_SIM':'Real + SimScale'};descriptions={'HARD_REPLAY':'困难真实50%＋自然回放50%','REAL_NATURAL':'全量真实自然采样','REAL_SIM':'真实75%＋自然合成25%'}
    fig,axes=plt.subplots(1,2,figsize=(13.5,4.7));data=[];rows=[];group_rows=[];budget=[];all_rows=[];noise_rows=[];component_rows=[]
    for i,d in enumerate(summaries):
        selection=read(d['selection']['path']);course=read(ROOT/f'manifests/{d["experiment"]}_COURSE_V1.json');kind=course['kind'];ax=axes[0 if kind=='SFT' else 1]
        x=[v['updates'] for v in selection['training']];y=[v['ePDMS'] for v in selection['curves']];ax.plot(x,y,marker='o',linestyle='-' if d['experiment'] in primary else '--',label=d['experiment']+' '+names[course['strategy']]);ax.scatter([x[d['selected_segment']]],[y[d['selected_segment']]],s=110,facecolors='none',edgecolors='black')
        indexed={r['population']:r for r in d['rows']};chosen=selection['training'][d['selected_segment']];total_seconds=sum(v['seconds'] for v in selection['training'])
        row=[d['experiment'],kind,(f"困难真实{course['hard_replay_ratio']*100:.0f}%＋自然回放" if course['strategy']=='HARD_REPLAY' else f"真实＋合成{course['synthetic_ratio']*100:.0f}%" if course['strategy']=='REAL_SIM' else '全量真实自然采样'),chosen['updates'],f'{indexed["TRAIN"]["ePDMS"]:.4f}',f'{indexed["TUNE"]["ePDMS"]:.4f}',f'{indexed["TEST"]["ePDMS"]:.4f}',f'{indexed["TEST"]["delta_IL"]:+.4f}',f'{d["delta_formal_main_TEST"]:+.4f}'];all_rows.append(row)
        if d['experiment'] in primary:rows.append(row)
        for r in aligned[(d['experiment'],'TEST')]:group_rows.append([d['experiment'],r['group'],r['scenes'],f'{r["mean_change"]:+.4f}',f'{r["contribution"]:+.4f}'])
        budget.append([d['experiment'],34329219,x[-1],f'{total_seconds/3600:.3f}',f'{16*total_seconds/3600:.3f}',selection['selected_segment']+1,'允许回退E0' if selection['E0_better'] else '更新后模型更高'])
        test=indexed['TEST'];noise_rows.append([d['experiment']]+[f'{v:.4f}' for v in test['per_noise']]+[f'{test["ePDMS"]:.4f}',f'{test["session_bootstrap_95CI"][0]:+.4f} 至 {test["session_bootstrap_95CI"][1]:+.4f}'])
        component_rows.append([d['experiment'],f'{indexed["TRAIN"]["ePDMS"]-indexed["TUNE"]["ePDMS"]:+.4f}',test['zero_outcomes']['updated'],test['zero_outcomes']['IL_Base']]+[f'{test["components"][key]["updated"]-test["components"][key]["IL_Base"]:+.5f}' for key in ['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound']])
        data.append(dict(experiment=d['experiment'],curve=selection,acceptance=d))
    cost_ledger=read(ROOT/'analysis/NATIVE_PUBLIC_RESOURCE_COST_V1.json');curve_diagnostics=read(ROOT/'analysis/ALL_NATIVE_TUNE_CURVE_DIAGNOSTICS_V1.json')
    assert cost_ledger['status']=='PASS_NATIVE_PUBLIC_TASK_RESOURCE_TIME_LEDGER' and curve_diagnostics['no_TEST_read']
    base=read(IL/'summary/TUNE/COMPLETE.json')['mean5']['IL_BASE']
    for ax,title in zip(axes,['Native diffusion IL / SFT','Native DiffGRPO / conditional v2 reward']):
        ax.axhline(base,color='#667085',ls='--',label='Original IL E0');ax.set_title(title);ax.set_xlabel('Successful parameter updates');ax.set_ylabel('Full TUNE ePDMS, mean S0-S4');ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.tight_layout();folder=ROOT/'analysis/report';folder.mkdir(parents=True,exist_ok=True);image=folder/'native_full_TUNE_curves.png';assert not image.exists();fig.savefig(image,dpi=170);plt.close(fig)
    normalized=ROOT/'analysis/SIX_NATIVE_RESULTS_V1.json';save(normalized,dict(status='ACCEPTED_SIX_NATIVE_FULL_POLICIES',experiments=data,main_TEST=91.03649903172263,Base_TEST=86.30030967784087,
       one_training_seed=20261027,family_roles=ref(ROOT/'resources/NATIVE_FAMILY_ROLES_V1.json'),source=ref(ROOT/'manifests/SOURCE_AUDIT_V1.json'),source_data=ref(ROOT/'manifests/DATA_V1.json'),curves=ref(image),cost_ledger=ref(ROOT/'analysis/NATIVE_PUBLIC_RESOURCE_COST_V1.json'),curve_quality_diagnostics=ref(ROOT/'analysis/ALL_NATIVE_TUNE_CURVE_DIAGNOSTICS_V1.json'),core_quality_alignment=ref(ROOT/'analysis/CORE_QUALITY_GROUP_ALIGNMENT_V1.json'),actual_source_exposure=ref(ROOT/'analysis/NATIVE_ACTUAL_SOURCE_EXPOSURE_V1.json')))
    section='<section id="native-posttraining"><h2>常规参数后训练能否替代表征修复？</h2><p>这一组比较直接从同一官方IL出发，继续训练原生规划器与接口投影，共34,329,219个参数；VLM冻结。推理只运行一个更新后的原生模型，不使用专家、A3、DrivoR视觉或评分分支，也不在线事后选轨迹。它是替代方法比较，不是删除修复模块的内部消融。</p>'
    leader=max((d for d in summaries if d['experiment'] in primary),key=lambda d:next(r['ePDMS'] for r in d['rows'] if r['population']=='TEST'))
    lead_test=next(r for r in leader['rows'] if r['population']=='TEST')
    section+=f'<p class="note">六个由完整TUNE冻结的代表中，最高TEST观察是{leader["experiment"]}：{lead_test["ePDMS"]:.4f}，相对原IL {lead_test["delta_IL"]:+.4f}，相对冻结修复主方法 {leader["delta_formal_main_TEST"]:+.4f}。这里只描述已冻结代表的测试观察，不再据此更换配方、权重或训练seed。</p>'
    rows.sort(key=lambda row:int(row[0][1:4]))
    section+=table(['组别','训练方式','数据','选中更新数','TRAIN','TUNE','TEST','相对IL Base','相对冻结主方法'],rows)
    section+='<p>六个逻辑组中，困难GRPO和合成SFT各保留原配比与唯一保守配比；代表仅由完整TUNE决定，所有尝试仍保留，不是新增训练seed或按TEST挑配方。</p>'
    section+='<p>原IL Base TEST为86.3003，冻结修复主方法为91.0365 ePDMS。六组均固定训练seed20261027，以完整TUNE 17,475例与五评价噪声选择检查点；五噪声不是五个训练seed。主方法属于既定最高TEST观察，两者选模来源不同，测试基准也已被历史研究使用，不能称独立盲测。</p><figure><img alt="native/full_TUNE_curves" src="data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode()+'"><figcaption>完整原始验证曲线；空心黑圈为所选更新后检查点，灰虚线为E0。各组按学习曲线充分训练，不强制等预算。</figcaption></figure>'
    section+='<details><summary>所有原配方与两项有限校准：完整结果</summary>'+table(['运行','方式','实际数据配比','所选更新数','TRAIN','TUNE','TEST','相对IL','相对主方法'],all_rows)+'<p>只按TUNE选择代表；未入选配方仍完整保留。图中实线为六逻辑组代表，虚线为其余配比对照，所有曲线均展示原始完整TUNE检查点；选择配比与权重均只读TUNE，不能把这项有限校准当作等配比算法因果比较。</p></details>'
    section+='<details><summary>训练充分性、选择、回退与成本</summary>'+table(['组别','可训练参数','全部成功更新','16卡参数更新段(h)','更新段占用GPU小时','所选检查段','E0比较'],budget)+'<p>表中只计本组正式参数更新段，评价与资产准备另列，不能据此宣称与修复全部离线流程严格等成本。初始观察窗为SFT六个采样轮、每轮1,341次成功更新，GRPO六段、每段512次；这不是硬停止上限。至少三次合理间隔的完整TUNE、有效优化及学习率尾段共同参与收尾：最后三点拟合斜率大于0.015分／检查点，或末次比此前最高高出0.03分，则在同一最低学习率继续三段，再完整复审；否则才按曲线平台／回落收尾。仍持续上升者先延长同一路线再冻结，不能为得到负结论短训即停。最好更新后模型均完整报告；若其TUNE低于原IL，同时注明部署允许回退E0，回退后的TEST为原IL的86.3003，并非再次按TEST选择。</p></details>'
    section+='<details><summary>五评价噪声、会话区间与关键分项</summary>'+table(['运行','S0','S1','S2','S3','S4','TEST均分','相对IL会话95%区间'],noise_rows)+table(['运行','TRAIN−TUNE','TEST零分输出数','IL零分输出数','NC均值变化','DAC均值变化','TTC均值变化'],component_rows)+'<p>零分统计单位为场景×噪声输出，共60,730个，不是独立场景数；分项变化是0至1原始量表上的均值差，不能相加还原最终乘法指标。区间对原IL逐场景差值按会话重采样，不包含训练seed不确定性。所有检查点的质量组诊断另存ALL_NATIVE_TUNE_CURVE_DIAGNOSTICS_V1.json；未新增选择规则。</p></details>'
    ledger_rows=[[name,row['tasks'],f'{row["GPU_hours"]:.3f}',f'{row["CPU_hours"]:.3f}'] for name,row in cost_ledger['totals'].items()]
    section+='<details><summary>公共任务实际资源占用账本</summary>'+table(['任务类别','已记录任务数','分配GPU小时','预留CPU小时'],ledger_rows)+'<p>按公共任务STARTED与退出时间逐项复核。资源占用时长不是设备实际算力利用率，也不包含实例空闲卡／空闲节点的计费时长；不同任务并行，不能把耗时相加作为端到端等待时间。此账本计本批已记录的原生准备、工程尝试、训练与评价，不含DSW调试或历史可复用资产成本；不据此宣称与修复方法严格等总预算。六组部署结构和原IL相同，仍只执行原生五步，无新增专家／评分分支；历史Base时延不冒充各新权重的专门实测。</p></details>'
    section+='<details><summary>改善与损伤发生在哪里？</summary>'+table(['组别','原IL五噪声质量组','TEST场景数','组内均分变化','对总体贡献'],group_rows)+'<p>正式分组严格沿用核心方法：原IL五噪声均分低于70、70至90（含90）、高于90；训练困难池使用原IL的S0&lt;70，两种定义不混同。恰90分的TRAIN／TUNE／TEST分别有326／72／38例，已统一归入中间组。原新增验收中使用≥90边界的辅助诊断保留，但不作为本表分组来源；总体指标和模型选择均未变化。逐场景差值的会话区间不包含训练seed不确定性，完整分项和五噪声结果见归一化证据。</p></details>'
    exposure=read(ROOT/'analysis/NATIVE_ACTUAL_SOURCE_EXPOSURE_V1.json');exposure_rows=[]
    for row in exposure['rows']:
        picked=row['selected_updated_checkpoint'];whole=row['all_completed_training'];exposure_rows.append([row['experiment'],picked['REAL'],picked['SYNTHETIC'],picked['unique_real_pool_entries'],picked['unique_synthetic_pool_entries'],f'{100*picked["actual_original_hard_fraction_all_examples"]:.2f}%',whole['successful_update_examples'],whole['unique_real_pool_entries'],whole['unique_synthetic_pool_entries']])
    section+='<details><summary>数据池与所选权重实际见过的数据，分别有多少？</summary>'+table(['运行','所选权重真实曝光','所选权重合成曝光','去重真实条目','去重合成条目','原S0困难实际曝光占比','全部训练曝光','全部去重真实','全部去重合成'],exposure_rows)+'<p>按已冻结的实际采样程序和每段seed重放，仅统计成功更新的输入，并与每段落盘REAL／SYNTHETIC计数核对。独立数据池为真实85,813、合成8,192、原S0困难3,926；池大小不等于所选早期权重已看过的数量。困难50%／25%指抽样来源，回放中也包含困难，实际困难占比会更高。自然真实来源按每段置换顺序读取；“采样轮”不能一律理解为所有真实样本完整一遍。GRPO每个场景曝光生成8条组内候选，不能把它们当作8个独立场景。来源去重不等于统计独立，也不能将各组不同实际曝光当作严格等预算数据消融。</p></details>'
    quality=read(ROOT/'acceptance/SYNTHETIC_GT_QUALITY_AUDIT_V1.json')['statistics']
    section+='<details><summary>方法、来源与解释边界</summary><p>SFT保留官方扩散噪声监督，以原始GT为目标，不使用GT优化状态或Oracle专家标签。DiffGRPO保留组大小8、原生去噪概率目标、折扣和BC系数0.1；真实训练奖励按官方v2计算，并使用固定原IL邻居的条件边际EC。最终评价始终重算当前完整策略的真实联合EC，不把条件奖励冒充完整ePDMS。参考IL包含自己的冻结接口投影，读取同一精确投影前输入。</p><p>两种算法均使用AdamW（beta＝0.9／0.95、weight decay＝1e−4），起始学习率1e−5余弦降至1e−6；必要尾段保持最低学习率。SFT全局batch64，DiffGRPO为16（官方RL启动器为64），后者是本次声明的后训练批量，不能称原论文整个训练过程的严格复现。单次GRPO更新含8个组内候选，部署不做组内选优；SFT保留原生扩散噪声监督，不简化成轨迹终点回归。</p><p>合成训练池取8,192个无结果筛选、来源去重的自然合成场景，两个算法使用同池；父池32,768例已审计。合成采用明确SYNTHETIC规则和实际支持时域，不启用不成立的人类违规豁免；移植GT不称人类记录。真实TUNE和TEST不混合成。所有学习率、有限修正和训练终点在检查点曲线中留痕，不以TEST调参，不自动补训练seed。</p>'
    section+=table(['合成监督核查','结果','任务类别'],[['几何／时序目标','8,192例均与各自生成场景的GT数组吻合'],['移植GT在官方合成规则下均分',f'{quality["mean_GT_ePDMS"]:.4f}'],['GT零分',quality['GT_zero']],['GT碰撞项失败',quality['GT_NC_failures']],['GT可行驶区项失败',quality['GT_DAC_failures']],['GT至少90分',quality['high_GT_ge90']]])
    section+='<p>来源合法、几何有效与行为高质量是不同条件；来源去重也不等于统计独立；NC和DAC失败可以重叠，不能相加当作独立场景数。以上是训练监督诊断，不是部署成绩，也未自动按分数删数据。若合成SFT不升，需要结合移植目标的质量解释，不能仅据此推断合成输入没有信息。</p><p>缓存的是冻结VLM的精确1536维输出，接口投影始终可更新；原生初始轨迹、真实梯度、v2奖励、断点及实际16卡分别验收。早期AMP缩放及多进程进度通道错误保留为工程记录，未作为科学负结果。不能从六组结果推出所有SFT／RL无效，也不宣称严格排除外部预训练及总计算成本差别。</p><pre>'+html.escape(str(normalized.resolve()))+'\n'+html.escape(str(ROOT/'CURRENT_HANDOFF.md'))+'</pre></details></section>'
    archive=ROOT/'source_audit/prior_accepted_report';prior=read(archive/'COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json');target=W/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'
    assert sha(target)==prior['report']['sha256'],'Preserve any newer concurrent report edit; review before integrating'
    old=(archive/'ablation_comprehensive.html').read_text();assert hashlib.sha256(old.encode()).hexdigest()==prior['report']['sha256']
    assert '<section id="cost">' in old;new=old.replace('<section id="cost">',section+'<section id="cost">',1).replace('<a href="#cost">','<a href="#native-posttraining">常规参数后训练对照</a><a href="#cost">',1)
    staged=folder/'ablation_comprehensive_with_native.html';assert not staged.exists();staged.write_text(new)
    save(ROOT/'acceptance/NATIVE_REPORT_STAGED_V1.json',dict(status='STAGED_NATIVE_CHAPTER_IN_COMBINED_REPORT',report=ref(staged),prior_original_report=prior['report'],normalized=ref(normalized),figures=[ref(image)],generator=ref(__file__),not_yet_overwritten=True))
    print('NATIVE_COMBINED_REPORT_STAGED_FOR_INDEPENDENT_QA',flush=True)
if __name__=='__main__':main()
