"""Stage a complete same-report integration; never promote without independent QA."""
from vp_common_v2 import *
import html,base64

FAMILIES={'P1':'上游LoRA＋GT轨迹','P2':'上游LoRA＋DiffGRPO','P3':'上下游联合＋GT轨迹','P4':'上下游联合＋DiffGRPO',
          'D1_H':'表征蒸馏H','D2_T':'轨迹蒸馏T','D3_HT':'联合蒸馏HT','C1':'语言全参＋GT轨迹','C2':'语言全参＋轨迹蒸馏'}
def esc(value):return html.escape(str(value))
def table(headers,rows,left=()):
    def cell(tag,j,value):return '<'+tag+(' class="vp-left"' if j in left else '')+'>'+esc(value)+'</'+tag+'>'
    return '<div class="vp-scroll"><table class="vp-table"><thead><tr>'+''.join(cell('th',j,x) for j,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(cell('td',j,x) for j,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def detail(title,body):return '<details><summary>'+esc(title)+'</summary>'+body+'</details>'
def pre(value):return '<pre style="max-height:500px;overflow:auto;white-space:pre-wrap">'+esc(json.dumps(value,ensure_ascii=False,indent=2))+'</pre>'

def main():
    setup('report_v16');import numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    records=[];out=ROOT/'analysis/report_v16';out.mkdir(parents=True,exist_ok=True)
    experiments=[f'S{i}' for i in range(226,244)]
    for cp in sorted((ROOT/'resources/conditional_models').glob('*_ACTIVATED.json')):
        extra=read(cp)['experiment']
        if extra not in experiments:experiments.append(extra)
    for exp in experiments:
        p=ROOT/'acceptance'/f'{exp}_FULL_V1.json';accepted=read(p);assert accepted['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
        cfg=read(ROOT/'configs'/f'{exp}.json');selection=read(ROOT/'selection'/exp/'BEST_TUNE.json');assert selection['status']=='COMPLETE_TUNE_SELECTED'
        quality=read(ROOT/'analysis'/f'{exp}_QUALITY_V2.json');assert quality['status']=='PASS_VLM_QUALITY_COMPONENT_AND_MATCHED_CONTROL_COMPARISONS'
        training=[]
        for point in selection['rows']:
            d=read(ROOT/'runs'/exp/'formal'/f"segment{point['segment']:02d}/COMPLETE.json");assert d['world']==16 and not d['engineering_only'];training.append(d)
        manifest=read(ROOT/'runs'/exp/'formal/segment00/INITIALIZATION.json')['manifest']
        diagnostics=[]
        if cfg['expert_teacher_only']:
            for pop in ['TRAIN','TUNE','TEST']:
                path=ROOT/'analysis/diagnostic'/exp/'formal'/pop/'COMPLETE.json';d=read(path);assert d['status']=='PASS_FROZEN_VLM_ERROR_DIAGNOSTIC_PANELS';diagnostics.append(dict(data=d,source=ref(path)))
        records.append(dict(exp=exp,cfg=cfg,accepted=accepted,selection=selection,quality=quality,training=training,manifest=manifest,diagnostics=diagnostics,source=ref(p)))
    cost=read(ROOT/'analysis/VLM_PUBLIC_COST_LEDGER_V1.json');assert cost['status']=='PASS_VLM_PUBLIC_RESOURCE_TIME_LEDGER'
    recipe_cost=read(ROOT/'analysis/VLM_PER_RECIPE_COST_COMPARISON_V2.json');assert recipe_cost['status']=='PASS_PER_RECIPE_TRAINING_AND_SHARED_WORKFLOW_COSTS' and recipe_cost['model_count']==len(experiments)
    native_cost=read(ROOT/'analysis/NATIVE_PER_RECIPE_COSTS_V1.json');assert native_cost['status']=='PASS_EIGHT_NATIVE_PER_RECIPE_PUBLIC_COST_RECONSTRUCTION' and len(native_cost['models'])==8
    native_scope=read(ROOT/'analysis/NATIVE_COST_COMPLETE_SCOPE_V1.json');assert native_scope['status']=='PASS_NATIVE_ACCEPTED_LINEAGE_AND_OTHER_ATTEMPTS_RECONCILED'
    hardware_cost=read(ROOT/'analysis/COST_ACCELERATOR_IDENTITIES_V1.json');assert hardware_cost['status']=='PASS_RECORDED_CONTROL_AND_MAIN_PUBLIC_TASK_ACCELERATOR_IDENTITIES'
    main_cost=read(ROOT/'analysis/MAIN_WORKFLOW_COST_RECONSTRUCTION_V2.json');assert main_cost['status']=='PASS_TRACEABLE_MAIN_TRAINING_TASK_AND_SHARED_CONSTRUCTION_BOUNDARIES' and sha(recipe_cost['main_recipe_cost_source']['path'])==recipe_cost['main_recipe_cost_source']['sha256']
    deployment=read(ROOT/'acceptance/VLM_DEPLOYMENT_V3.json');assert deployment['status']=='PASS_VLM_SELECTED_ORIGINAL_IMAGE_DEPLOYMENT_AND_REUSE'
    closed=read(ROOT/'acceptance/CONDITIONAL_SCOPE_REVIEW_V1.json');assert closed['status']=='PASS_VLM_CONDITIONAL_SCOPE_REVIEW'
    interpretation=read(ROOT/'analysis/REPORT_INTERPRETATION_V1.json');assert interpretation['based_on_all_18_and_conditions']
    coverage=read(ROOT/'analysis/VLM_SAMPLING_COVERAGE_V2.json');assert coverage['status']=='PASS_ACTUAL_SOURCE_EXPOSURE_AND_UNIQUE_COVERAGE'
    coverage_by={row['experiment']:row for row in coverage['rows']};assert set(coverage_by)==set(experiments)
    TEST_metadata=read(ROOT/'acceptance/TEST_SELECTION_METADATA_AUDIT_V1.json');assert TEST_metadata['status']=='PASS_ALL_ACTIVATED_MODELS_TUNE_SELECTION_AND_TEST_METADATA_ERRATUM' and TEST_metadata['count']==len(experiments)
    selected_RL=read(ROOT/'acceptance/VLM_SELECTED_RL_SIGNAL_V1.json');assert selected_RL['status']=='PASS_TUNE_SELECTED_RL_NATIVE_SIGNAL_DEBUG_CHECKS'
    diagnostic_acceptance=read(ROOT/'acceptance/TEACHER_DIAGNOSTICS_IDENTITY_V1.json');assert diagnostic_acceptance['status']=='PASS_TEACHER_DIAGNOSTIC_SELECTED_SOURCE_POPULATION_AND_NUMBERS' and diagnostic_acceptance['count']==24
    byexp={x['exp']:x for x in records};representatives={f:max([x for x in records if x['cfg']['family']==f],key=lambda x:x['accepted']['populations']['TUNE']['ePDMS']) for f in FAMILIES}
    ordinary=max([x for x in records if not x['cfg']['expert_teacher_only']],key=lambda x:x['accepted']['populations']['TUNE']['ePDMS'])
    distilled=max([x for x in records if x['cfg']['expert_teacher_only']],key=lambda x:x['accepted']['populations']['TUNE']['ePDMS'])
    fig,axes=plt.subplots(3,3,figsize=(14,10))
    for f,ax in zip(FAMILIES,axes.flat):
        for x in [r for r in records if r['cfg']['family']==f]:
            points=x['selection']['rows'];steps=[x['training'][j]['completed_updates'] for j in range(len(points))]
            ax.plot([0,*steps],[90.68569827006704,*[p['ePDMS'] for p in points]],marker='o',label=x['cfg']['sampling']+(' calibration' if x['cfg'].get('conditional_parent') else ''))
        ax.axhline(90.68569827006704,color='grey',linestyle='--',linewidth=.8);ax.set_title(f);ax.set_xlabel('Optimizer updates');ax.set_ylabel('Full TUNE ePDMS');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();figure=out/'ALL20_FULL_TUNE.png';assert not figure.exists();fig.savefig(figure,dpi=170);plt.close(fig)
    rows=[];budgets=[];sampling=[];components=[];groupdetails=[];teacher=[];pairs=[];fallback=[];repro=[];calls=[]
    meta=read(NV/'resources/DATA.json');testids=sorted(meta['indices']['TEST']);sessions=np.array([meta['rows'][i]['session'] for i in testids]);names,owner=np.unique(sessions,return_inverse=True)
    rng=np.random.default_rng(SEED);draw=rng.integers(len(names),size=(2000,len(names)));counts=np.bincount(owner)
    for f in FAMILIES:
        a=next(x for x in records if x['cfg']['family']==f and x['cfg']['sampling']=='NAT' and not x['cfg'].get('conditional_parent'));b=next(x for x in records if x['cfg']['family']==f and x['cfg']['sampling']=='H50' and not x['cfg'].get('conditional_parent'))
        arrays=[np.load(read(x['accepted']['populations']['TEST']['source']['path'])['result']['path']) for x in [a,b]];delta=(arrays[1]-arrays[0]).mean(1)
        sums=np.bincount(owner,weights=delta);boot=sums[draw].sum(1)/counts[draw].sum(1);lo,hi=np.quantile(boot,[.025,.975])
        pairs.append([f,FAMILIES[f],f'{delta.mean():+.4f}',f'[{lo:+.4f}, {hi:+.4f}]'])
    calibrations=[x for x in records if x['cfg'].get('conditional_parent')]
    if calibrations:
        ca=next(x for x in calibrations if x['cfg']['sampling']=='NAT');cb=next(x for x in calibrations if x['cfg']['sampling']=='H50')
        arrays=[np.load(read(x['accepted']['populations']['TEST']['source']['path'])['result']['path']) for x in [ca,cb]];delta=(arrays[1]-arrays[0]).mean(1)
        sums=np.bincount(owner,weights=delta);boot=sums[draw].sum(1)/counts[draw].sum(1);lo,hi=np.quantile(boot,[.025,.975])
        pairs.append(['C1 lowLR+warmup','语言全参GT（条件校准）',f'{delta.mean():+.4f}',f'[{lo:+.4f}, {hi:+.4f}]'])
    for x in records:
        exp=x['exp'];cfg=x['cfg'];pop=x['accepted']['populations'];sel=x['selection'];q=x['quality'];train=x['training'];parameters=x['manifest']['trainable_parameters'];test=pop['TEST']['ePDMS']
        backoff=sel['updated_best_below_E0']
        fallback.append([exp,f"{pop['TUNE']['ePDMS']:.4f}",f'{test:.4f}','原IL' if backoff else exp,f'{86.30030967784087 if backoff else test:.4f}'])
        first_task=ROOT/'resources/submissions'/f'b16_vlm_{exp.lower()}_train_s00_v1.json'
        initial=ROOT/'runs'/exp/'formal/segment00/INITIALIZATION.json'
        repro.append(dict(experiment=exp,config=ref(ROOT/'configs'/f'{exp}.json'),initialization=ref(initial),
            first_training_task=ref(first_task),actual_submission=read(first_task),
            full_TUNE_selection=ref(ROOT/'selection'/exp/'BEST_TUNE.json'),final_acceptance=x['source']))
        scope='语言全参＋P' if cfg['language_scope']=='FULL' else '语言LoRA＋P'+('＋G' if cfg['joint_head'] else '')
        matched=next(r for r in q['rows'] if r['population']=='TEST').get('against_matched_native_head')
        rows.append([exp,FAMILIES[cfg['family']]+('（低LR＋warmup校准）' if cfg.get('conditional_parent') else ''),cfg['sampling'],scope,f'{parameters/1e6:.2f}',f"{pop['TRAIN']['ePDMS']:.4f}",f"{pop['TUNE']['ePDMS']:.4f}",f'{test:.4f}',f'{test-86.30030967784087:+.4f}',f'{test-91.03649903172263:+.4f}',f"{matched['mean']:+.4f}" if matched else '—'])
        exposures=[v['exposure'] for d in train for v in d['rank_statistics']];total=sum(z['total'] for z in exposures);srcH=sum(z['source_HARD'] for z in exposures);actualH=sum(z['hard_actual'] for z in exposures)
        cv=coverage_by[exp];assert cv['completed_course']['exposures']==total
        kind=cfg['kind'];student_plans=8*total if kind=='GRPO' else total if kind in ['T','HT'] else 0
        reference_plans=total if kind=='GRPO' else 0;reward_labels=8*total if kind=='GRPO' else 0
        native_GT_predictions=total if kind=='SFT' else 0
        calls.append([exp,kind,total,native_GT_predictions,student_plans,reference_plans,reward_labels])
        sampling.append([exp,cfg['sampling'],total,cv['completed_course']['unique_scenes'],cv['completed_course']['repeated_exposures'],total-srcH,srcH,actualH,f'{actualH/total:.2%}',cv['selected_weight_history']['exposures'],cv['selected_weight_history']['unique_scenes']])
        top=max(z['peak_GiB'] for d in train for z in d['rank_statistics']);gpu=sum(z['GPU_hours'] for z in cost['rows'] if z['experiment']==exp and z['category']=='formal_parameter_training')
        budgets.append([exp,len(train),sel['best']['segment']+1,train[-1]['completed_updates'],next(d['completed_updates'] for d in train if d['segment']==sel['best']['segment']),f'{gpu:.2f}',f'{top:.2f}',bool(sel['updated_best_below_E0'])])
        for qr in q['rows']:
            for group in qr['groups']:groupdetails.append([exp,qr['population'],group['label'],group['scenes'],f"{group['mean_change']:+.4f}",f"{group['contribution']:+.4f}"])
        if representatives[cfg['family']]['exp']==exp:
            qr=next(z for z in q['rows'] if z['population']=='TEST');g=qr['groups'];ci=qr['against_IL']['paired_session_CI95']
            components.append([exp,cfg['sampling'],*[f"{v['contribution']:+.4f}" for v in g],f"{qr['against_IL']['mean']:+.4f}",f'[{ci[0]:+.4f}, {ci[1]:+.4f}]',qr['zero_removed_exposures'],qr['zero_added_exposures']])
        if cfg['expert_teacher_only']:
            dtrain=next(z['data'] for z in x['diagnostics'] if z['data']['population']=='TRAIN');dtest=next(z['data'] for z in x['diagnostics'] if z['data']['population']=='TEST')
            dtrain=next(z for z in dtrain['summaries'] if z['panel']=='natural_512');dtest=next(z for z in dtest['summaries'] if z['panel']=='natural_512')
            qr=next(z for z in q['rows'] if z['population']=='TEST');t=qr['actual_fixed_teacher'];teacher.append([exp,cfg['kind'],cfg['sampling'],f"{t['ePDMS']:.4f}",f'{test:.4f}',f"{100*t['student_gain_absorption']:.2f}%",f"{dtrain['H_error_absorbed']:.2%}",f"{dtest['H_error_absorbed']:.2%}",f"{dtrain['T_error_absorbed']:.2%}",f"{dtest['T_error_absorbed']:.2%}"])
    prefix=read(ROOT/'analysis/CAUSAL_PREFIX_TEACHER_DIAGNOSIS_V1.json');ht=read(ROOT/'acceptance/HT_CALIBRATION_V1.json')
    section='<section id="vlm-posttraining"><style>.vp-scroll{overflow:auto}.vp-table th,.vp-table td{text-align:center}.vp-table .vp-left{text-align:left}.vp-table{font-variant-numeric:tabular-nums}</style><h2>后训练对照：更新表征，还是显式修复？</h2>'
    section+='<p>前一节更新动作头与接口投影，本节进一步更新语言骨干，并检验能否把当前共享修复教师吸收到单模型。九类方法首轮全部比较自然采样与困难回放，共18组；全语言SFT另有两组较小学习率＋warmup的条件校准，旧结果完整保留。部署均为更新后VLM加原生G五步，不保留在线专家选择、辅助三步模型或评分器。</p>'
    for paragraph in interpretation['paragraphs']:section+='<p>'+esc(paragraph)+'</p>'
    section+='<p>只按完整TUNE选择的常规后训练代表为 '+esc(ordinary['exp'])+'，TEST '+f"{ordinary['accepted']['populations']['TEST']['ePDMS']:.4f}"+'；蒸馏代表为 '+esc(distilled['exp'])+'，TEST '+f"{distilled['accepted']['populations']['TEST']['ePDMS']:.4f}"+'。这两个代表的选择没有读取TEST；完整矩阵同时保留所有配置。</p>'
    section+=table(['编号','研究方案','数据','更新范围','可训练M','TRAIN','TUNE','TEST','相对IL','相对主方法','相对同采样头后训练'],rows,left=(1,3))
    section+='<p>IL Base为86.3003，冻结修复主方法为91.0365 ePDMS。主方法是历史TEST最高观察；本节检查点按TUNE选取，选模身份不同。GT、真实奖励与Oracle教师标签包含的信息也不同，不视为严格等监督或等总计算比较。首轮均为一个训练seed20261027，五个评价噪声不代表五次独立训练。</p>'
    section+=detail('展开：测试元数据字段纠正与实际选模时间线',
        '<p>冻结评价脚本曾将test_not_for_training_selection写成population不等于TEST，导致TEST原元数据的该布尔值为False。原文件和全部分数不改写；独立接受改为核查实际证据：所有候选检查点只依据完整TUNE、最佳记录与不可变review哈希相同、训练曝光只来自TRAIN、TEST任务提交及生成均晚于权重冻结，且输出确属该权重。每个模型另存溯源接受，CSV／数组／官方联合EC覆盖和数值校验保持。这个字段修正不等于将历史反复使用的TEST重新声明为独立盲测。</p>'+pre(dict(
            discovery=ref(ROOT/'acceptance/TEST_METADATA_ERRATUM_DISCOVERY_V1.json'),all_models=ref(ROOT/'acceptance/TEST_SELECTION_METADATA_AUDIT_V1.json'))))
    section+='<h3>困难回放改变了什么？</h3><p>H50每个有效batch的一半来自原IL在TRAIN的S0 ePDMS＜70困难池3,926例，另一半来自全TRAIN自然回放。回放可能再次抽到困难场景，因此来源比例50%不等于实际困难比例50%。</p>'
    section+=table(['家族','方案','H50−NAT TEST','会话配对95%区间'],pairs,left=(1,))
    section+='<p>各臂独立充分训练并按TUNE选模，实际训练量可能不同；上述区间反映会话抽样，不能代替训练seed不确定性。</p>'
    section+=detail('展开：实际场景曝光与采样来源',table(['编号','数据','完成课程曝光','独立场景','重复曝光','自然来源','困难来源','实际困难曝光','实际困难比例','所选权重曝光','所选独立场景'],sampling))
    section+='<p>所选权重只继承其选中检查点及之前的训练，不能把随后为确认平台而继续完成的曝光计为该权重见过的数据。独立场景数由真实曝光流合并去重，不把各段独立计数相加。困难身份按原IL的S0＜70；自然来源仍可含困难场景。</p>'
    section+=detail('展开：全参SFT稳定校准的触发与公平范围',pre(read(ROOT/'resources/FULL_SFT_CONDITIONAL_CALIBRATION_TASKS_V1.json'))+'<p>原配方两臂均有至少两个完整TUNE点后，仍明显低于E0，且TRAIN面板显示自然来源保持漂移，才启用两臂校准。语言/P学习率分别3e−7/1e−6、首134更新warmup，其余原生GT目标、初始化、六段预算和采样不变。未使用TEST触发；学习率与warmup一起改变，因此不能把差值单独归因于其中一个因素。</p>')
    section+='<h3>改善来自哪里，是否损伤原有能力？</h3><p>下表每个家族仅用TUNE选出的代表；列值为对总体TEST相对Base增益的贡献，三组贡献相加等于总增益。零分统计单位是场景×评价噪声。</p>'
    section+=table(['代表','数据','Base＜70贡献','Base[70,90]贡献','Base＞90贡献','总体增益','会话95%区间','零分恢复','新增零分'],components)
    section+=detail('展开：全部配置的TRAIN／TUNE／TEST分组',table(['编号','集合','原IL组','场景数','组内变化','总体贡献'],groupdetails))
    section+='<p>质量分组按原IL五噪声均分定义，训练困难池按S0定义，二者不同。旧动作头报告的高分边界使用≥90，本节统一按[70,90]与＞90重算匹配比较，保留原历史表。</p>'
    section+='<h3>教师很强，学生到底学到了多少？</h3><p>H、T、HT和全参T使用同一当前D48／K32／λ1共享库的实际Oracle分支。教师不是逐场景GT优化端点，也不是辅助三步轨迹。完整教师政策重新聚合官方相邻帧项；下面行为吸收率用完整TEST真实增益计算，H／T吸收率来自各集合独立固定的自然512例面板，不能混称总体成绩。</p>'
    section+=table(['编号','监督','数据','完整教师TEST','学生TEST','行为增益吸收','TRAIN H吸收','TEST H吸收','TRAIN T吸收','TEST T吸收'],teacher)
    section+='<p>相同输入前缀不能读取后面的图像，但全局修复可以把场景相关位移写入前缀。当前TRAIN自然512例中，精确前缀分成 '+str(prefix['exact_input_prefix_groups'])+'组，原Base前缀均值逐值相同；教师前缀均值的条件方差／Jensen口径占初始完整接口误差约 '+f"{100*prefix['relative_fraction']:.4f}%"+'。这是有限面板上的结构限制，不能解释全部蒸馏差距，也不意味着行为必须精确复刻hidden。</p>'
    minifits=[read(ROOT/'analysis'/f'{exp}_MINIFIT_V1.json') for exp in ['S234','S236']]
    section+=detail('展开：128例小训练集拟合、因果前缀、修改位置及补空间诊断',pre(dict(minifits=minifits,prefix_conflict=prefix,
        diagnostics=[dict(experiment=x['exp'],panels=[z['source'] for z in x['diagnostics']]) for x in records if x['diagnostics']],independent_diagnostic_acceptance=ref(ROOT/'acceptance/TEACHER_DIAGNOSTICS_IDENTITY_V1.json'))) )
    optrows=[];optproofs=[]
    baseline_fit=read(ROOT/'analysis/S234_MINIFIT_V1.json')
    optrows.append(['原学习率','无',baseline_fit['curve'][0]['H'],baseline_fit['curve'][-1]['H'],f"{baseline_fit['H_absorbed']:.2%}",f"{baseline_fit['T_absorbed']:.2%}"])
    for scope in ['lr100_w32_v1','lr010_w0_v1','lr010_w32_v1']:
        pp=ROOT/'analysis'/f'H_OPTIMIZATION_{scope}.json';cal=read(pp)
        assert cal['status']=='PASS_MATCHED_TRAIN_ONLY_OPTIMIZATION_CALIBRATION' and cal['same_initial_H_T']
        optproofs.append(ref(pp));optrows.append([str(cal['learning_rate_multiplier'])+'倍',cal['warmup_updates'],cal['curve'][0]['H'],cal['curve'][-1]['H'],f"{cal['H_absorbed']:.2%}",f"{cal['T_absorbed']:.2%}"])
    section+='<h3>先检查拟合，再解释蒸馏差距</h3><p>固定128例TRAIN、256次更新的诊断中，T误差按S0代理损失评估，训练轮换五噪声；它既不是留出噪声泛化，也不是ePDMS增益。针对H拟合不足，保留原配方，再做如下有限学习率与warmup检查。所有对照使用同样的128例、初始化、样本顺序、有效batch及H目标，不使用TUNE或TEST选择这些小面板结果。</p>'
    section+=table(['语言及P学习率','warmup更新','初始H','256更新H','H误差下降','S0轨迹代理误差下降'],optrows)
    section+=detail('展开：有限优化诊断的全部曲线及来源',pre(dict(decision=ref(ROOT/'resources/H_OPTIMIZATION_CALIBRATION_GRAPH_V1.json'),results=optproofs)))
    section+='<h3>完整验证曲线与训练预算</h3><figure><img alt="九类方法NAT和H50的完整TUNE曲线" src="data:image/png;base64,'+base64.b64encode(figure.read_bytes()).decode()+'"><figcaption>每一点均为完整17,475例、S0—S4实际政策官方v2聚合；横轴是实际优化更新次数，虚线是原IL。不同算法的batch和每步开销不同，不代表等GPU预算。</figcaption></figure>'
    section+=table(['编号','完成分段','所选分段','训练至更新','选中更新','训练GPU时','峰值GiB','所选TUNE低于E0'],budgets)
    native_source=read(NATIVE/'manifests/SOURCE_AUDIT_V1.json')['local'];assert sha(native_source['path'])==native_source['sha256']
    save(out/'TRAINING_BEHAVIOR_CALLS_V1.json',dict(status='DERIVED_FROM_ACTUAL_COMPLETED_EXPOSURE_AND_FROZEN_NATIVE_PROTOCOL',
        headers=['experiment','kind','completed_exposures','native_GT_denoiser_predictions','student_full_trajectories','frozen_reference_full_trajectories','real_reward_labels'],
        rows=calls,source_model=ref(ROOT/'frozen/vp002/vp_model_v3.py'),native_head_source=native_source,
        not_Python_call_or_FLOP_instrumentation=True,excludes_evaluation_diagnosis_deployment=True))
    section+=detail('展开：训练中的行为生成与真实奖励用量',table(['编号','目标','实际曝光','GT单步噪声预测','学生完整轨迹','冻结参考完整轨迹','真实奖励条数'],calls)+
        '<p>上述数目由实际完成的场景曝光及冻结原生代码推算，不是Python调用次数或FLOP测量。原生GT SFT每曝光预测一个采样时间步，不执行完整G五步采样；H只计算接口损失；T／HT每曝光运行一次学生G五步，教师目标读取既有缓存。DiffGRPO每曝光新采样8条学生轨迹并评分，另采样1条冻结原IL参考链用于BC；参考链不送奖励评分。轨迹合批不减少条数。策略与BC的log-prob重算、梯度检查点重算均包含在实测资源时间中，不另冒充新轨迹。此表不含正式评价、诊断、部署或历史构库反馈。</p>')
    section+='<p>所有更新后检查点均低于E0时，同时保留最好更新后模型与允许回退原IL的口径，不强制部署退化模型。没有因为早期低于主方法便提前结束；延长、校准与必要重复按TRAIN／TUNE和显式条件记录处理。</p>'
    section+=detail('展开：依据TUNE决定是否回退原IL的完整数值',table(['编号','更新后最好TUNE','对应TEST','允许E0时选择','允许E0的TEST'],fallback)+'<p>E0的TUNE为90.6856983、TEST为86.3003097；是否回退只看TUNE。更新后的最好模型保留在主矩阵，不能用回退掩盖其退化，也不读TEST决定回退。</p>')
    section+=detail('展开：监督、精度、冻结边界与可复现步骤',
      '<ol><li>从同一官方原IL独立初始化。视觉、视觉到语言连接、文本嵌入与词表头冻结；所有组更新1536→384接口。LoRA覆盖28层Q/K/V/O及MLP，rank32、alpha64、dropout0；全参更新语言block与末端Norm，不包含视觉和嵌入。</li>'
      '<li>LoRA用FP32增量权重、原BF16语言前向；全参用逐叶FP32训练master并按原BF16前向，保留全层检查点重算。动作头冻结只禁止权重更新，保留损失到上游的梯度。</li>'
      '<li>SFT沿用原生GT扩散训练目标，不使用修复表征。DiffGRPO同场景8候选，原生去噪折扣与参考BC；参考使用原IL隐藏状态及原头，不能随学生条件漂移。训练采用已声明的固定IL邻居条件奖励，正式评价重算当前模型全部相邻输出。</li>'
      '<li>H监督真实完整接口；T匹配同场景同噪声的原G完整五步轨迹，XY分别除40／10后SmoothL1，航向采用0.1×(1−cos差)。HT按32例TRAIN梯度定标，λH=1，λT='+f"{ht['lambda_T']:.8f}"+'，两种采样使用相同系数。</li>'
      '<li>初始LoRA／全参语言学习率分别3e−5／3e−6，P／G为1e−5；AdamW(0.9,0.95)、weight decay1e−4、全局裁剪1。初始执行沿用连续余弦、无独立warmup，与PLAN建议存在明确差异；没有把未实施warmup写成已实施。有限校准及其结果见条件记录。</li>'
      '<li>SFT／H／T／HT初始6×1341更新、有效batch64；RL初始6×512、batch16。每128次保存优化器及各rank RNG，更新后权重跨16卡哈希一致。达到初始预算后仍上升则审查延长，平台判断依据完整TUNE，不依据TEST。</li>'
      '<li>只缓存冻结视觉／连接／嵌入后、语言骨干前的输入，保留所有原图路径。缓存与原图前向及梯度逐值核查；可训练语言输出实时重算。缺缓存时合法回退原图，不改变样本。</li>'
      '<li>先DSW单卡原图E0、真实梯度、权重恢复，随后实际16卡。正式场景与五噪声全量输出后，重算官方v2联合EC；检查覆盖、来源哈希、零分及分项，而非只看进程或队列COMPLETE。</li></ol>'+pre(closed))
    section+=detail('展开：逐模型复现入口、真实训练参数与依赖来源',
        '<p>下面列出每个模型的冻结配置、初始参数审计、首段实际提交参数及完整选模记录。配置给出损失、采样、学习率与课程，提交记录给出真正执行的脚本、资源与前置条件；后续分段由对应review脚本接续。复现应使用新的任务ID及独立运行目录，保留原有数据和权重身份，不对既有结果目录原样重复执行。</p>'+pre(dict(
            data=ref(ROOT/'manifests/DATA.json'),frozen_language_inputs=ref(ROOT/'acceptance/FROZEN_LANGUAGE_INPUT_FULL_V2.json'),
            raw_input_and_frozen_teacher=ref(ROOT/'acceptance/DATA_AND_TEACHER_IDENTITY_V1.json'),models=repro)))
    perfrows=[]
    for row in deployment['rows']:perfrows.append([row['experiment'],f"{row['P50_ms']:.3f}",f"{row['P95_ms']:.3f}",f"{row['peak_allocated_GiB']:.3f}",row.get('reuse_for','')])
    signal_rows=[]
    for exp,proof in selected_RL['rows'].items():
        sig=read(proof['path']);rr=sig['records']
        signal_rows.append([exp,len(rr),sum(x['policy_gradients']['language']>0 for x in rr),float(np.mean([x['details']['reward_SD'] for x in rr])),sum(x['details']['ties'] for x in rr),max(max(c['fraction_at_or_below_minus5'],c['fraction_at_or_above2']) for x in rr for c in x['logprob_clamps'])])
    section+=detail('展开：选中RL权重的原生信号核查',table(['模型','固定TRAIN例数','非零语言政策梯度','组内奖励SD均值','全同分组数','最大log-prob边界比例'],signal_rows)+'<p>这是同一固定8例TRAIN的调试面板，既非总体奖励分布，也非训练seed复验。保留原生loss、奖励、log-prob裁剪与冻结参考，不修改参数。奖励全同分时允许政策梯度为零；不能把这种情况自动判为梯度断开。完整训练采样trace与E0面板另保留。</p>')
    section+='<h3>训练成本：一次配方与共享构建分别报告</h3><p>下面比较一套冻结主配方与每一套独立后训练／蒸馏配方。本轮六节点和主方法A3／F任务均由公共节点指纹核验为16卡PPU-ZW810E；历史GT与反馈任务的卡型未从卡数臆测，保留其原始分配卡时，不能当作跨硬件等算力。GPU时是任务分配卡数×实际运行小时，CPU时是预留核数×任务小时；二者均不是实测算力利用率、FLOP或货币费用。训练任务时间包含其加载、同步、检查点和IO，另列的rank训练循环时间不能再加一次。候选标签、验证选模与最终评价单独计算，不能只报可学习参数较少就断言整个方法便宜。</p>'
    main_rows=[]
    main_labels={
        'GT_initial_3926':('初始GT辅助优化（3,926例）','离线配对','包含先导及正式分片；先导结果复用，逐例优化不重复计数。'),
        'GT_A64_WARM_1557':('未成功样本加强（1,557例）','离线配对','全部尝试计费，不能只计算新成功的17例。'),
        'K32_space_cluster_and_six_folds_fit':('子空间、分组与K32拟合','CPU构库','该任务同时拟合正式库和五折库，不按折数均分耗时。'),
        'K32_shared_lambda1_lambda1p5_all_population_feedback':('两档力度完整候选反馈','共享标签','覆盖λ1／1.5与TRAIN／TUNE／TEST；不是单力度训练成本。'),
        'K32_feedback_merge_and_Oracle_analysis':('反馈合并与事后分析','CPU标签与分析','必要缓存合并与额外Oracle分析在同一任务中，无法拆分。'),
        'A3_seed27_all4epochs':('三步辅助模型A3（4轮）','参数训练','原IL独立初始化；完整四轮，包含加载、同步与保存。'),
        'A3_all_population_candidate_query_cache':('全数据候选行为缓存','冻结预测','包括TRAIN／TUNE／TEST，单列为训练前的预测资产。'),
        'F_seed27_R2_all4epochs':('评分模块F（4轮）与内联评价','训练及评价','同一任务内完成训练、E0及各轮TUNE、最终TRAIN／TEST，未单独计时。')}
    for st in main_cost['stages']:
        label,kind,note=main_labels[st['stage']]
        main_rows.append([label,kind,f"{st['allocated_GPU_hours']:.3f}",f"{st['reserved_CPU_hours']:.3f}",f"{st['summed_task_wall_seconds']/3600:.3f}",note])
    section+=table(['主方法环节','成本类型','分配GPU时','预留CPU时','任务墙钟之和 h','范围说明'],main_rows,left=(0,1,5))
    section+='<p>主方法A3四轮与F四轮所在任务合计 '+f"{main_cost['A3F_training_containing_tasks_allocated_GPU_hours']:.3f}"+' GPU时；其中F任务还串行完成E0及各轮TUNE和最终TRAIN／TEST，现有记录不能拆出其纯参数更新耗时，故此为含训练任务的资源时间。GT配对优化、构库与真实候选反馈另列，绝不能悄悄按零计费。历史K32反馈任务同时计算λ1／1.5和完整TRAIN／TUNE／TEST，实测共享开销 '+f"{next(x['allocated_GPU_hours'] for x in main_cost['stages'] if x['category']=='shared_label_construction'):.3f}"+' GPU时，无法无依据地均分成λ1单独训练成本。这些记录支持比较各环节的实际投入，尚不能据此声称完整冷启动工作流一定比所有后训练方案便宜。</p>'
    crows=[];vrows=[]
    for cr in recipe_cost['rows']:
        cc=cr['completed_course'];sc=cr['selected_training_prefix'];cv=coverage_by[cr['experiment']];ev=cr['evaluation']
        assert cc['exposures']==cv['completed_course']['exposures'] and sc['exposures']==cv['selected_weight_history']['exposures']
        crows.append([cr['experiment'],cr['kind'],cr['sampling'],f"{cr['trainable_parameters']/1e6:.2f}",sc['successful_optimizer_updates'],cc['successful_optimizer_updates'],sc['exposures'],cc['exposures'],f"{sc['allocated_GPU_hours']:.3f}",f"{cc['allocated_GPU_hours']:.3f}",f"{cc['summed_task_seconds']/3600:.3f}",f"{cc['reserved_CPU_hours']:.3f}",f"{cc['peak_allocated_GiB']:.3f}"])
        vrows.append([cr['experiment'],f"{ev['TUNE']['gpu_pool']['allocated_GPU_hours']:.3f}",f"{sum(v['reserved_CPU_hours'] for v in ev['TUNE'].values()):.3f}",f"{ev['TRAIN']['gpu_pool']['allocated_GPU_hours']:.3f}",f"{ev['TEST']['gpu_pool']['allocated_GPU_hours']:.3f}",f"{sum(v['reserved_CPU_hours'] for pop in ['TRAIN','TEST'] for v in ev[pop].values()):.3f}"])
    section+=table(['编号','目标','采样','可训练M','所选更新','完成更新','所选曝光','完成曝光','所选前缀GPU时','完整训练GPU时','训练任务时长之和h','训练CPU时','训练峰值GiB'],crows)
    section+='<p>所选前缀为最终权重实际继承的历史训练；完整训练预算还包括随后用于确认平台的分段，二者同时保留。训练任务时长之和只累加实际训练任务，训练之间的排队／验证间隔不包含其中；它也不是整项研究从开始到结束的日历时长。前缀不是事先知道最佳停止点后的反事实最低成本。普通GT／奖励后训练不需要专家教师；H／T／HT及全参T依赖同一库与真实反馈，因此其学生训练数字只是边际成本，完整方法还需前置构建。各目标batch、实际曝光、生成条数和充分训练课程不同，没有宣称等总计算。</p>'
    ncrows=[]
    for nc in native_cost['models']:
        ns=nc['selected_training_prefix'];nn=nc['complete_selection_course']
        ncrows.append([nc['experiment'],nc['kind'],nc['strategy'],f"{nc['trainable_parameters']/1e6:.2f}",ns['successful_optimizer_updates'],nn['successful_optimizer_updates'],ns['sampled_scene_exposure'],nn['sampled_scene_exposure'],f"{ns['allocated_GPU_hours']:.3f}",f"{nn['allocated_GPU_hours']:.3f}",f"{nn['reserved_CPU_hours']:.3f}",f"{nn['peak_recorded_rank0_allocated_GiB']:.3f}"])
    section+=detail('展开：八套历史动作头配方的完整成本',table(['编号','目标','采样','可训练M','所选更新','完成更新','所选曝光','完成曝光','所选前缀GPU时','完整训练GPU时','训练CPU时','记录峰值GiB'],ncrows,left=(2,))+'<p>原动作头汇总漏掉了六套初始配方各自的segment00／01，本次从公共任务起止凭证补回12项，共34.587分配GPU时；原账本和全部历史结果原样保留。八套配方的72个正式训练任务共179.492分配GPU时，这是整批探索量，不能拿来与主方法一次训练相比。表内每行才是单配方成本；峰值仅为原记录rank0的最大值，未声称全16卡最大值。自然SFT每段实际抽样85,824次，超过独立真实场景数的重复曝光照实计数；GRPO曝光是场景数，另有组内8条生成，不能按更新次数直接比较算力。冻结VLM缓存复用，历史卡型若无记录不推断。各自完整验证与最终评价开销保存在逐配方记录。</p>'+pre(dict(native_per_recipe=ref(ROOT/'analysis/NATIVE_PER_RECIPE_COSTS_V1.json'),scope_notes=native_cost['scope_notes'])))
    section+=detail('展开：每套配方的验证选模与最终评价开销',table(['编号','TUNE生成GPU时','TUNE预留CPU时','TRAIN生成GPU时','TEST生成GPU时','TRAIN＋TEST预留CPU时'],vrows)+'<p>TUNE统计该模型全部正式检查点的完整验证；TRAIN／TEST为冻结权重后的最终评价。GPU生成、CPU官方评分和合并可并行运行，任务墙钟之和不等于用户实际等待时间。当前策略相邻输出聚合仍按原正式协议执行。</p>')
    section+=detail('展开：逐任务时间证据、共享成本边界和历史动作头对照',pre(dict(per_recipe=ref(ROOT/'analysis/VLM_PER_RECIPE_COST_COMPARISON_V2.json'),main=ref(ROOT/'analysis/MAIN_WORKFLOW_COST_RECONSTRUCTION_V2.json'),native_head=recipe_cost['native_head_control_cost_source'],native_per_recipe=ref(ROOT/'analysis/NATIVE_PER_RECIPE_COSTS_V1.json'),hardware=ref(ROOT/'analysis/COST_ACCELERATOR_IDENTITIES_V1.json'),hardware_archives=ref(ROOT/'analysis/COST_ACCELERATOR_IDENTITY_SNAPSHOTS_V1.json'),scope=ref(ROOT/'analysis/COST_ACCOUNTING_SCOPE_V1.json'),units_and_limits=recipe_cost['units_and_limits']))+'<p>公共记录保留全部已落盘任务的起止时间、资源与脚本哈希，工程失败、调试、额外诊断和整批20组探索总量另列，不将整批之和与主方法一次运行比较。官方IL与DrivoR预训练、原有冻结特征缓存标明复用；未记录的历史DSW调试不伪造工时。旧驻留启动器的CPU任务可能占据整节点，任务声明GPU=0也不等于云端无需付费，本文不据此计算账单。</p>')
    section+='<p>另有用户明确授权的空档GPU填充进程，属于非科研基础设施计算，其任务前缀与账目独立；不计入任何模型训练、样本曝光或低成本论证。若另行汇报平台GPU利用率，须单列其中是否包含填充，不能当作有效科研利用率。</p>'
    section+='<h3>部署成本：原图端到端与训练投入分开计算</h3>'+table(['模型','原图P50 ms','原图P95 ms','峰值GiB','执行图复用范围'],perfrows,left=(4,))
    section+='<p>同型号单卡、batch1、共同128场景、充分暖机、每场景重复计时；输入是原JPEG与车辆状态，缓存特征不进入计时。只保留不改变五噪声轨迹与真实结果的工程优化。全参训练master可一次物化为相同BF16推理权重，RL训练参考分支部署时移除；LoRA是否合并及相应核对以实际性能记录为准。预取等待、磁盘读取和嵌套视觉／VLM区间单列，不把分段P50相加。</p>'
    section+=detail('展开：公共任务资源时间、复用成本与工程记录',pre(dict(cost_totals=cost['totals'],cost_source=str(ROOT/'analysis/VLM_PUBLIC_COST_LEDGER_V1.json'),
         reservation_time_not_utilization=True,historical_expert_feedback_GT_optimization_external_pretraining_not_included=True,
         cache=ref(ROOT/'acceptance/FROZEN_LANGUAGE_INPUT_FULL_V2.json'),deployment=ref(ROOT/'acceptance/VLM_DEPLOYMENT_V3.json'),
         initial_ESTale_recovery=ref(ROOT/'resources/S236_ESTALE_RECOVERY_V2.json'),
         public_QoS=ref(ROOT/'acceptance/CPU_EVAL_OVERLAP_SCOPE_V1.json'))))
    section+='<p>这些实验回答指定输入、更新范围和监督下的可学习性与收益；单次训练、代理目标、冻结视觉和原生RL约束限定结论。没有用一次负结果证明所有参数学习无效，也不把特权教师上限当作部署成绩。</p></section>'
    prior=read(ROOT/'source_audit/prior_accepted_report/SOURCE.json');archive=ROOT/'source_audit/prior_accepted_report/ablation_comprehensive.html';assert sha(archive)==prior['sha256'] and sha(prior['path'])==prior['sha256']
    old=archive.read_text();assert old.count('<section id="cost">')==1 and 'id="vlm-posttraining"' not in old
    # Reconcile the existing native chapter as well, so the same report does
    # not display two incompatible definitions of training resource hours.
    def replace_native_detail(document, title, replacement):
        start='<details><summary>'+title+'</summary>'
        assert document.count(start)==1
        left=document.index(start);right=document.index('</details>',left)+len('</details>')
        return document[:left]+replacement+document[right:]
    old_native_title='训练充分性、选择、回退与成本'
    left=old.index('<details><summary>'+old_native_title+'</summary>');right=old.index('</details>',left)
    original_body=old[left:right];explanation=original_body[original_body.index('<p>'):]
    explanation=explanation.replace('表中只计本组正式参数更新段，评价与资产准备另列，','表中按公共任务起止计本组正式训练任务，包含加载、同步、检查点及IO；评价与资产准备另列，')
    native_history_rows=[]
    for nc in native_cost['models']:
        cc=nc['complete_selection_course'];sel=read(nc['source_selection']['path'])
        native_history_rows.append([nc['experiment'],nc['trainable_parameters'],cc['successful_optimizer_updates'],f"{cc['summed_task_seconds']/3600:.3f}",f"{cc['allocated_GPU_hours']:.3f}",nc['selected_segment']+1,'允许回退E0' if sel['E0_better'] else '更新后模型更高'])
    old=replace_native_detail(old,old_native_title,detail(old_native_title,table(['组别','可训练参数','全部成功更新','正式训练任务h','分配GPU小时','所选检查段','E0比较'],native_history_rows)+explanation))
    category_labels={'accepted_lineage_parameter_training':'完整接受谱系的参数训练','full_policy_evaluation':'完整策略评价','failed_engineering_attempt':'失败的工程尝试','engineering_gates_preparation_or_management':'工程门、准备与管理'}
    native_category_rows=[[category_labels[r['category']],r['tasks'],f"{r['allocated_GPU_hours']:.3f}",f"{r['reserved_CPU_hours']:.3f}"] for r in native_scope['rows']]
    old=replace_native_detail(old,'公共任务实际资源占用账本',detail('公共任务实际资源占用账本',table(['任务类别','已记录任务数','分配GPU小时','预留CPU小时'],native_category_rows,left=(0,))+'<p>逐项核查公共STARTED和退出凭证，包含全部八个接受模型的72个正式训练段及已落盘的其他工程任务。训练前缀、完整课程和逐任务来源另见本报告成本节；失败工程尝试与科学训练分开。资源占用不是实测GPU利用率或账单，任务墙钟之和也不是日历等待时间。不含未记录的DSW调试与既有IL预训练、冻结特征等共享资产，未将复用当作零原始成本。旧账本与原报告归档保留，当前表使用完整凭证范围。</p>'+pre(ref(ROOT/'analysis/NATIVE_COST_COMPLETE_SCOPE_V1.json'))))
    new=old.replace('<section id="cost">',section+'<section id="cost">',1)
    assert interpretation.get('executive_reviewed') is True and interpretation.get('executive_replacements')
    for edit in interpretation['executive_replacements']:
        assert new.count(edit['old'])==1,edit['old'][:100]
        new=new.replace(edit['old'],edit['new'],1)
    anchor='<a href="#native-posttraining">常规参数后训练对照</a>';assert old.count(anchor)==1
    new=new.replace(anchor,'<a href="#native-posttraining">动作头后训练对照</a><a href="#vlm-posttraining">上游后训练与教师蒸馏</a>',1)
    staged=out/'ablation_comprehensive.html';assert not staged.exists();staged.write_text(new)
    save(ROOT/'acceptance/REPORT_STAGED_V16.json',dict(status='STAGED_COMPLETE_VLM_REPORT_FOR_INDEPENDENT_QA',report=ref(staged),figure=ref(figure),prior=prior,
        all_formal_and_activated_models=[x['source'] for x in records],model_count=len(records),deployment=ref(ROOT/'acceptance/VLM_DEPLOYMENT_V3.json'),conditional_scope=ref(ROOT/'acceptance/CONDITIONAL_SCOPE_REVIEW_V1.json'),
        requires_numeric_source_check_links_visual_inspection_and_scope_review=True))
    print('VLM_COMPREHENSIVE_REPORT_STAGED_NOT_PROMOTED',flush=True)
if __name__=='__main__':main()
