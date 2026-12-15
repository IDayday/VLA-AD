"""Stage a coherent B16 report extension, preserving every previous section byte.

Requires all four complete curves, full final results and cost ledgers. Staging
never overwrites the formal report; independent QA/visual review must promote it.
"""
from cpt_common_v1 import *
import base64, html


def esc(value):
    return html.escape(str(value))


def table(headers,rows,left=()):
    def cell(tag,value,column):
        attr=' class="left"' if column in left else ''
        return f'<{tag}{attr}>{esc(value)}</{tag}>'
    return '<div class="scroll"><table><thead><tr>'+''.join(cell('th',v,i) for i,v in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(cell('td',v,i) for i,v in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'


def details(title,body):
    return '<details><summary>'+esc(title)+'</summary>'+body+'</details>'


def number(value,digits=4):
    return '—' if value is None else f'{value:.{digits}f}'


def main():
    import numpy as np
    out=ROOT/'analysis/report_v1'
    assert not out.exists()
    experiments=['S248','S249','S250','S251']
    chosen={e:read(ROOT/'analysis'/e/'SELECTED_V1.json') for e in experiments}
    outcomes={e:read(ROOT/'analysis'/e/'OUTCOMES_V1.json') for e in experiments}
    costs={e:read(ROOT/'analysis'/e/'COSTS_V1.json') for e in experiments}
    metrics={e:read(ROOT/'analysis'/e/'TRAINING_METRICS_V1.json') for e in experiments}
    cfgs={e:read(ROOT/'configs'/(e+'.json')) for e in experiments}
    for e in experiments:
        assert chosen[e]['no_unscored_checkpoint_excluded'] and chosen[e]['TEST_not_used']
        assert chosen[e]['finished_budget_epochs'] in ((20,30) if cfgs[e]['kind']=='SFT' else (10,))
        assert outcomes[e]['status']=='PASS_CPT_FULL_ORDINARY_RESULTS_COHORTS_AND_FIXED_COMPARISONS'
        assert [r['scenes'] for r in outcomes[e]['rows']]==[85813,17475,12146]
    out.mkdir(parents=True)
    original=W/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'
    source=ref(original)
    previous=original.read_text()
    assert 'id="long-budget-posttraining"' not in previous
    backup=out/'FORMAL_REPORT_BEFORE_CPT.html'
    backup.write_bytes(original.read_bytes())
    assert sha(backup)==source['sha256']
    os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/report_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(2,2,figsize=(11.8,7.2),sharey=True)
    labels={'S248':'Joint SFT / H50','S249':'Native DiffGRPO / H50','S250':'Joint SFT / Natural','S251':'Native DiffGRPO / Natural'}
    for ax,e in zip(axes.flat,experiments):
        curve=chosen[e]['complete_curve']
        ax.plot([0]+[r['epoch'] for r in curve],[90.68569827006704]+[r['ePDMS'] for r in curve],marker='o',ms=3,lw=1.5,color='#176a86')
        ax.axhline(90.68569827006704,color='#999',ls=':',lw=1)
        pick=chosen[e]['chosen']
        ax.scatter([pick['epoch']],[pick['ePDMS']],color='#b97e22',s=60,zorder=3,label='TUNE-selected')
        ax.set_title(labels[e])
        ax.set_xlabel('Nominal epoch')
        ax.set_ylabel('Full TUNE ePDMS')
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    figure.tight_layout()
    png=out/'full_TUNE_curves.png'
    svg=out/'full_TUNE_curves.svg'
    figure.savefig(png,dpi=190,bbox_inches='tight')
    figure.savefig(svg,bbox_inches='tight')
    plt.close(figure)
    body=['<section id="long-budget-posttraining"><h2>充分预算后训练：直接更新原模型能做到多少？</h2>', '<p>本节证据冻结时间：'+esc(stamp())+'；下文保留此前全部实验。</p>',
          '<p>这四组补足前面短课程的预算边界：分别从同一原始IL出发，以真实GT联合训练语言骨干、接口与完整动作头，或以真实v2奖励训练接口与完整动作头。两种方法各比较困难来源50%＋自然回放50%与自然采样。每组独立完整TUNE选模，再评价TRAIN／TUNE／TEST；不将旧短课程的权重作为本节初始化。</p>',
          '<p class="note">一个训练seed20261027，S0—S4是五个动作噪声。所列区间是固定权重下的会话配对区间，不代表多训练seed稳定性。当前正式修复参照仍为冻结IL／v2／D48／K32／λ1：TEST 91.036499；原IL Base为86.300310。</p>']
    rows=[]
    for e in experiments:
        t=next(r for r in outcomes[e]['rows'] if r['population']=='TEST')
        rows.append([e,labels[e],chosen[e]['finished_budget_epochs'],number(chosen[e]['chosen']['epoch'],2),number(t['ePDMS']),f'{t["gain"]:+.4f}',f'{t["versus_formal_repair"]:+.4f}',number(t['gain_CI95'][0])+' — '+number(t['gain_CI95'][1])])
    body.append(table(['编号','方法／采样','完成轮数','选中轮','TEST','相对IL Base','相对正式修复','增益会话95%区间'],rows,left=(1,)))
    test_rows={e:next(r for r in outcomes[e]['rows'] if r['population']=='TEST') for e in experiments}
    if all(r['versus_formal_repair']<0 for r in test_rows.values()):
        body.append('<p>本批四套完整课程的TUNE代表均未达到正式修复主方法；这说明在所测试的更新范围、采样和预算内，延长直接后训练没有自动替代内部修复与选择。它不是对所有后训练方法的否定，也不能把本批单训练种子的差距写成跨种子稳定优势。</p>')
    rl=['S249','S251']
    if all(test_rows[e]['gain']<0 for e in rl):
        body.append('<p>两组DiffGRPO的全部规定完整TUNE检查点都已补齐，各自完成10轮后才确定代表；最终TEST仍低于原IL。困难采样也未改善该配方。v2奖励代理、更新步幅与能力保持都可能影响结果，本实验尚未分离其原因，不能据此归因于动作头没有能力。</p>')
    body.append('<figure><img style="width:100%;height:auto" alt="四组完整验证学习曲线" src="data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()+'"><figcaption>每点均为17,475例完整TUNE、五噪声、当前策略完整官方EC聚合。RL含约0.25与0.5轮早期点；训练仍完成10轮。金色点仅由TUNE选出，TEST不参与课程延长及检查点选择。</figcaption></figure>')
    full=[]
    for e in experiments:
        for row in outcomes[e]['rows']:
            full.append([e,row['population'],row['scenes'],number(row['ePDMS']),f'{row["gain"]:+.4f}',' / '.join(number(x,3) for x in row['per_noise'])])
    body.append(details('完整三集合、五噪声结果',table(['组','集合','场景','ePDMS','相对原IL','S0—S4'],full,left=(5,))))
    budgets=[]
    for e in experiments:
        c=cfgs[e]
        budgets.append([e,'全语言Transformer＋接口＋完整原生头' if c['kind']=='SFT' else '接口＋完整原生头；VLM冻结',c['sampling'],
                       '语言3e-6；接口／头1e-5' if c['kind']=='SFT' else '1e-4',
                       '1轮warmup；余弦至峰值0.1倍；有依据时续至30轮' if c['kind']=='SFT' else '10轮逐epoch余弦至0；无warmup',
                       '真实GT原生扩散噪声目标' if c['kind']=='SFT' else '原生group8 DiffGRPO；参考BC0.1；真实v2条件奖励'])
    body.append(details('实际配置、数据和训练图',table(['组','更新范围','数据','峰值LR','调度','监督'],budgets,left=(1,3,4,5))+
         '<p>真实TRAIN为85,813例，原IL S0 ePDMS＜70的固定困难池为3,926例；自然回放包含困难场景。全局batch64，16卡各4场景，SFT按微批累积。每名义轮1,341个有效更新、85,824次实际曝光，多出的11次明确记录。视觉、连接器和词嵌入冻结；联合SFT只复用语言层之前的冻结输入，语言前向与反向完整重算。RL复用接口之前的冻结1536维输出，当前策略与冻结IL参考各走自己的projector。</p>'))
    curves=[]
    for e in experiments:
        for row in chosen[e]['complete_curve']:
            curves.append([e,row['update'],number(row['epoch'],3),number(row['ePDMS']),'选中' if row['update']==chosen[e]['chosen']['update'] else '保留'])
    body.append(details('全部完整TUNE候选，未按TEST删点',table(['组','有效更新','名义轮','TUNE','状态'],curves)))
    extensions=[]
    for e in ['S248','S250']:
        d=read(ROOT/'analysis'/e/'EXTENSION_DECISION_V1.json')
        extensions.append([e,number(d['gain_recent_vs_early']),number(d['recent5_slope']),str(d['paired_session_CI95']),30 if d['extend_to30'] else 20])
    body.append(details('20→30轮的事前冻结判据与实际决定',table(['组','18—20轮最好相对1—15轮增益','最近5轮斜率','配对区间','最终轮数'],extensions,left=(3,))+
         '<p>要求新最好权重出现在18—20轮、相对前15轮增益至少0.05、最近5轮斜率为正且会话配对区间下界大于0。满足者从E20完整优化状态续10轮，学习率从E20终点连续下降至其一半；其他组完成20轮收尾。未根据TEST或训练损失改门槛。</p>'))
    harm=[]
    for e in experiments:
        t=next(r for r in outcomes[e]['rows'] if r['population']=='TEST')
        for g in t['original_IL_fixed_groups']:
            harm.append([e,g['group'],g['scenes'],number(g['original_IL']),number(g['posttrained']),number(g['delta']),number(g['whole_population_contribution'])])
    body.append(details('原IL固定分组的改善与误伤',table(['组','原IL分组','场景','原IL','后训练','组内变化','对总体贡献'],harm)))
    components=[]
    for e in experiments:
        t=next(r for r in outcomes[e]['rows'] if r['population']=='TEST')
        for name,value in t['actual_components'].items():
            components.append([e,name,number(value['mean_on_valid'],5),value['valid_scene_noises'],value['missing_scene_noises']])
    body.append(details('TEST真实评价分项及有效覆盖',table(['组','实际分项','有效均值','有效场景×噪声','缺失'],components,left=(1,))))
    cr=[]
    for e in experiments:
        c=costs[e]
        cr.append([e,c['updates_selected'],c['effective_scenes_selected'],number(c['selected_training_prefix']['GPU_hours'],3),
                   number(c['whole_training_course']['GPU_hours'],3),number(c['validation_and_final_evaluation']['GPU_hours'],3),
                   number(c['whole_training_course']['reserved_CPU_hours'],3)])
    body.append('<h3>单套模型的成本：训练前缀与完整选模课程分开</h3>'+table(['组','所选更新','所选有效曝光','前缀分配卡时','整课程卡时','验证／终评卡时','整课程预留CPU核时'],cr))
    body.append('<p>卡时按公共任务真实分配和结束计算，包含其必要初始化与检查点I/O，不是货币账单或有效算力百分比。CPU列是资源预留核时；本节冻结训练脚本未测完整进程树CPU忙时，不把预留量冒充实测忙时。DSW／16卡工程门、共享E0基准、冻结缓存及公共预训练依赖分账。非科研空档／尾部填充不计任何模型成本。正文原核心工作流的GT优化、构库、反馈、辅助模型及评分训练成本继续保留，不拿单个小模块与本节完整课程错位比较。</p>')
    b21=W/'1113-minimal_repair_workflow_cost_batch21'
    b21_final=read(b21/'acceptance/FINAL_DELIVERY_V2.json')
    assert b21_final['all_required_work_complete']
    build=read(b21/'costs/PER_GROUP_TOTALS.json')['groups']['G1_FULL_REFERENCE']
    reconstruction=read(b21/'acceptance/G1_FULL_REFERENCE.json')['results']['TEST']['ePDMS']
    body.append('<p>完整方法的成本另有独立复建计量：第21批G1以同一构库及训练协议得到TEST '+
        number(reconstruction)+'，声明的单方法完整构建为'+
        number(build['cold_single_method']['allocated_GPU_hours'],3)+' GPU-h；若共同前置资产已经可用，增量为'+
        number(build['existing_shared_assets_incremental']['allocated_GPU_hours'],3)+
        ' GPU-h。前者包括原图缓存、Base评价、GT优化、构库、候选反馈、A/F训练及完整TUNE选模，终评和工程另列。它不是仅A/F的小计，也不是原历史主权重重新测得的费用。本节表格中的训练卡时则不含已复用输入缓存的原始建设成本，因此不将两个不同范围直接换算为“便宜多少倍”。详细阶段账可在第21批独立报告复核。</p>')
    body.append(details('硬件、实际训练时长、曝光与峰值显存',table(['组','设备／卡数','训练任务墙钟之和h','整课程有效场景曝光','独立场景覆盖','策略候选','参考链','峰值Torch分配GiB'],[[e,' / '.join(costs[e]['devices'])+' ×16',number(costs[e]['actual_training_task_wall_seconds_sum']/3600,3),costs[e]['effective_scenes_whole'],costs[e]['unique_scenes_in_successful_attempts'],costs[e]['policy_group_candidates_whole'],costs[e]['reference_BC_chains_whole'],number(costs[e]['torch_peak_allocated_GiB'],3)] for e in experiments],left=(1,))))
    body.append(details('更新参数与训练吞吐的统一口径',table(
        ['组','可训练参数M','完整更新步数','完成轮数','训练源场景','实际见过的独立场景','训练循环及检查点墙钟h','场景／秒','每更新秒'],
        [[e,number(metrics[e]['trainable_parameters']/1e6,3),metrics[e]['optimizer_updates'],metrics[e]['completed_epochs'],
          metrics[e]['source_pool_scenes'],metrics[e]['unique_observed_scenes'],
          number(metrics[e]['kernel_and_checkpoint_wall_seconds_sum']/3600,3),
          number(metrics[e]['throughput_scenes_per_second'],3),number(metrics[e]['mean_update_seconds'],4)] for e in experiments])+
        '<p>吞吐按16rank中较慢者的各训练段耗时之和计算，包含数据等待和检查点，初始化另在公共任务卡时内。并行rank不累加成墙钟；如有无法恢复的前缀计时，则明确保留缺口，不计算伪完整吞吐。本四组冻结生产脚本没有完整进程树CPU忙时、总驻留参数和经同图验证的FLOPs探针，这些项保留未测，不能用预留CPU核时或参数量启发式冒充。强化学习还包含冻结参考策略，策略候选与参考链分别计数；不把本四组成本与只更新F的消融成本混为同一范围。</p>'))
    code=read(ROOT/'source_audit/OFFICIAL_UPSTREAM_V1.json')
    body.append(details('官方实现与v2迁移边界',
         '<p>上游commit '+esc(code['commit'])+'。原生forward、组采样、对数概率、参考BC及初始化默认值均与冻结官方源码核验。必要变化是v2奖励、H50采样、16卡全局64、冻结输入复用及已验证混合精度工程。</p>'+
         '<p>训练奖励使用当前场景的in／out边际EC、原IL S0邻居固定，是条件训练代理；最终每个模型重建自身完整官方EC。若曲线退化，不能把此代理与联合EC的差异隐去，也不能据本配方推论所有RL都存在相同上限。</p>'+
         '<p>PPU低精度反向存在同状态重放波动。恢复检查的损失、随机状态与保存文件身份一致，梯度差异处于常规重放波动范围；不声称训练权重逐位可重现。完整配置、课程、种子、模型及检查点身份保留供复查。</p>'))
    body.append(details('复现与验收入口','<pre>'+esc(json.dumps(dict(root=str(ROOT),configs=[ref(ROOT/'configs'/(e+'.json')) for e in experiments],
         source=ref(ROOT/'source_audit/RUNTIME_METHODS_AND_DIFFERENCES_V1.json'),data=ref(ROOT/'acceptance/ASSET_DATA_IDENTITY_V1.json'),
         selections=[ref(ROOT/'analysis'/e/'SELECTED_V1.json') for e in experiments],outcomes=[ref(ROOT/'analysis'/e/'OUTCOMES_V1.json') for e in experiments],
         costs=[ref(ROOT/'analysis'/e/'COSTS_V1.json') for e in experiments],
         training_metrics=[ref(ROOT/'analysis'/e/'TRAINING_METRICS_V1.json') for e in experiments]),ensure_ascii=False,indent=2))+'</pre>'))
    body.append('<p class="note">充分预算是本节声明的20／必要30轮与10轮，不等于穷尽所有后训练方法。对照可以优于修复，也可以低于修复；统一如实呈现。部署均为一个单前视原生模型输出一次G5，不使用测试时多候选择优。</p></section>')
    fragment=''.join(body)
    insertion='<section id="cost"'
    assert previous.count(insertion)==1
    merged=previous.replace(insertion,fragment+insertion,1)
    nav='<a href="#cost"'
    assert merged.count(nav)==1
    newnav='<a href="#long-budget-posttraining">充分预算后训练</a>'
    merged=merged.replace(nav,newnav+nav,1)
    # Prove all older text/figures survived exactly, not just their final table.
    assert merged.replace(fragment,'',1).replace(newnav,'',1)==previous
    report=out/'ablation_comprehensive_with_CPT.html'
    report.write_text(merged)
    save(ROOT/'acceptance/REPORT_STAGED_V1.json',dict(status='STAGED_CPT_MERGED_REPORT_REQUIRES_INDEPENDENT_QA',time=stamp(),
         report=ref(report),figure=ref(png),source_formal_report=source,backup=ref(backup),
         previous_report_content_byte_preserved=True,experiments=experiments))
    print('CPT_MERGED_REPORT_STAGED',str(report),flush=True)


if __name__=='__main__':
    main()
