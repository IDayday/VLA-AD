"""Stage seven-route report only after scientific results, interpretation and costs exist."""
from b19_common import *
import html,base64

LABELS={
 'R1_LORA_SFT':'LoRA＋投影，GT轨迹SFT', 'R2_LORA_GRPO':'LoRA＋投影，GRPO',
 'R3_JOINT_SFT':'LoRA＋投影＋动作头，GT轨迹SFT','R4_JOINT_GRPO':'LoRA＋投影＋动作头，GRPO',
 'R5_FULL_SFT':'全语言＋投影，GT轨迹SFT','R6_LORA_DISTILL':'LoRA专家蒸馏（H/T/HT共同竞争）',
 'R7_FULL_T':'全语言＋投影，专家轨迹蒸馏'}

def escape(x):return html.escape(str(x))
def number(x,digits=4):return '—' if x is None else f'{float(x):.{digits}f}'
def table(headers,rows,left=()):
    def cell(tag,v,j):return f'<{tag} class="left">{escape(v)}</{tag}>' if j in left else f'<{tag}>{escape(v)}</{tag}>'
    return '<div class="table"><table><thead><tr>'+''.join(cell('th',x,j) for j,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(cell('td',x,j) for j,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def detail(title,body):return '<details><summary>'+escape(title)+'</summary>'+body+'</details>'
def evidence(path):return '<p class="evidence">'+escape(path)+'</p>'

def main():
    import numpy as np
    out=ROOT/'analysis/report_v7';assert not out.exists()
    reps=read(ROOT/'manifests/ROUTE_REPRESENTATIVES_V1.json');assert reps['status']=='ALL_SEVEN_REPRESENTATIVES_FROZEN'
    costs=read(ROOT/'analysis/PER_ROUTE_COSTS_V2.json');assert costs['status']=='PASS_B19_S2_PER_ROUTE_COSTS_WITH_REPAIR_PREFIXES_AND_RESOURCE_RETRIES'
    interpretation=read(ROOT/'analysis/REPORT_INTERPRETATION_V1.json');assert interpretation['all_seven_results_reviewed'] and interpretation['cost_scope_reviewed']
    packing=read(ROOT/'resources/GT_PACKING_POLICY_V1.json');assert packing['status']=='ACTIVE_FUTURE_INDEPENDENT_GT_PACKING_AFTER_DSW_EXACT_GATE'
    assert read(branch_root('R2_LORA_GRPO')/'acceptance/REAL16_initial_PACK4_V1.json')['status']=='PASS_B19_GT_REAL16_UPDATED_BASE_PACK4'
    actual={};chosen={};outcomes={};behavior={};costby={r['branch']:r for r in costs['routes']};model_index=[]
    materialization=read(ROOT/'acceptance/FULL_LANGUAGE_MATERIALIZATION_DSW_V1.json');assert materialization['status']=='PASS_DSW_EXACT_FULL_LANGUAGE_MASTER_MATERIALIZATION'
    for branch in BRANCHES:
        root=branch_root(branch);actual[branch]=read(root/'acceptance/FULL_RESULTS_V1.json');chosen[branch]=read(root/'base/SOURCE_SELECTION_V1.json')
        outcomes[branch]=read(root/'acceptance/OUTCOME_ANALYSIS_V1.json')
        behavior[branch]=read(root/'acceptance/A3_BEHAVIOR_DIAGNOSIS_V1.json');assert behavior[branch]['status']=='COMPLETE_B19_FULL_A3_BEHAVIOR_DIAGNOSIS'
        assert {r['population']:r['scenes'] for r in behavior[branch]['rows']}=={'TRAIN':85813,'TUNE':17475,'TEST':12146}
        assert read(root/'acceptance/METADATA_SCOPE_V1.json')['status']=='PASS_B19_S2_ACTUAL_BASE_SCOPE_AND_LEGACY_LABEL_EXPLANATION'
        assert actual[branch]['status']=='PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE'
        assert outcomes[branch]['status']=='PASS_B19_S2_FIXED_COHORT_COMPONENT_AND_MAIN_COMPARISONS'
        cfg=read(actual[branch]['config']['path']);a3=root/'workflow/runs'/cfg['name']/'formal/epoch4/COMPLETE.json'
        model_index.append(dict(branch=branch,source=chosen[branch]['chosen'],original_IL=ref(NV/'il_baseline/resources/MODEL.json'),
            native_G=ref(root/'base/COMPLETE.json'),post_conditions=ref(root/'input_cache_post/v1/COMPLETE.json'),
            library=actual[branch]['library'],A3=read(a3)['weights'],F=actual[branch]['scorer'],
            F_epoch=actual[branch]['TUNE_selected_epoch'],configuration=actual[branch]['config'],source_code=ref(ROOT/'resources/WORKFLOW_RUNTIME_BUILD_V1.json'),
            submitted_initial_workflow=ref(root/'resources/INITIAL_WORKFLOW_TASKS_V1.json'),submitted_A64_workflow=ref(root/'resources/A64_WORKFLOW_TASKS_V1.json'),submitted_feedback_and_training=ref(root/'resources/FEEDBACK_WORKFLOW_TASKS_V1.json'),
            metadata_scope=ref(root/'acceptance/METADATA_SCOPE_V1.json'),behavior_diagnosis=ref(root/'acceptance/A3_BEHAVIOR_DIAGNOSIS_V1.json'),resource_policy=ref(ROOT/'resources/GT_PACKING_POLICY_V1.json')))
    resources=read(ROOT/'acceptance/RESOURCE_STAGE_SNAPSHOT_V1.json');assert resources['status']=='PASS_B19_RESOURCE_SNAPSHOT_WITH_SHARED_NODES_CONTINUING_B16'
    extra_cost=read(ROOT/'analysis/NONRESEARCH_AUXILIARY_COSTS_SNAPSHOT_V4.json')
    out.mkdir(parents=True,exist_ok=False)
    save(ROOT/'manifests/FINAL_MODELS_V7.json',dict(status='FROZEN_SEVEN_ROUTE_REPAIRED_MODELS',models=model_index,
        original_assets_still_required=True,not_a_merged_standalone_package=True,time=stamp()))
    # Publication-style standalone chart; no external fonts or dependencies.
    os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/report_mpl');import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    names=[b.split('_')[0] for b in BRANCHES];rows=[next(x for x in actual[b]['rows'] if x['population']=='TEST') for b in BRANCHES]
    x=np.arange(7);fig,ax=plt.subplots(figsize=(11.8,4.6))
    for offset,key,color,label in [(-.25,'Base_ePDMS','#93a3b6','Posttrained Base'),(0,'ordinary_ePDMS','#126d86','Base + learned repair'),(.25,'Oracle_ePDMS','#d7a545','Privileged expert Oracle')]:
        values=[r[key] for r in rows];bars=ax.bar(x+offset,values,.23,color=color,label=label)
        for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+.07,f'{value:.2f}',ha='center',fontsize=7)
    ax.axhline(86.30030967784087,color='#555',ls=':',lw=1,label='Original IL Base')
    ax.axhline(91.03649903172263,color='#8b486e',ls='--',lw=1,label='Frozen original IL + repair')
    lo=min(85.,min(r['Base_ePDMS'] for r in rows)-.8);hi=max(r['Oracle_ePDMS'] for r in rows)+1.2
    ax.set_ylim(lo,hi);ax.set_xticks(x,names);ax.set_ylabel('TEST ePDMS');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=3,fontsize=8,frameon=False);fig.tight_layout()
    png=out/'seven_routes.png';svg=out/'seven_routes.svg';fig.savefig(png,dpi=200,bbox_inches='tight');fig.savefig(svg,bbox_inches='tight');plt.close(fig)
    nav=[('question','研究问题'),('result','七路线结果'),('source','代表如何选'),('workflow','完整工作流'),('diagnosis','修复与误伤'),('cost','成本账'),('reproduce','复现与限制')]
    body=['<header><p class="eyebrow">第十九批 · 第二阶段 · NAVSIM v2</p><h1>后训练之后，还剩多少可以共享的表征修复？</h1><p>七类后训练／蒸馏代表，各自重建一次完整修复流程；单前视，D48／K32／λ1，训练seed20261027。</p></header>']
    body.append('<section id="question"><h2>先增强Base，再检查修复是否仍然互补</h2><p>第一阶段只更新动作头与接口。本阶段的七条路线都更新了语言骨干，因此必须重新计算其语言输出、失败配对、子空间、专家与选择器。旧IL库或旧选择结果不能代替这项验证。</p>')
    body += ['<p>'+escape(p)+'</p>' for p in interpretation['paragraphs']]
    body.append('<p class="note">每条源路线按完整TEST最高观察选代表；源运行内部的检查点仍由完整TUNE选取。修复评分器也按完整TUNE选epoch。这是有历史TEST选择的观察，不是一次新的盲测；每条仅一个训练seed，五个动作噪声不等于五个训练seed。</p></section>')
    body.append('<section id="result"><h2>普通模型与专家上限分别报告</h2>')
    body.append(table(['路线','源模型','新Base','新库Oracle','普通修复','相对自身Base','相对原IL修复','F所选epoch'],[
        [b.split('_')[0],chosen[b]['chosen']['experiment'],number(r['Base_ePDMS']),number(r['Oracle_ePDMS']),number(r['ordinary_ePDMS']),f"{r['gain']:+.4f}",f"{r['relative_to_frozen_main_TEST']:+.4f}",actual[b]['TUNE_selected_epoch']] for b,r in zip(BRANCHES,rows)]))
    body.append('<figure><img alt="七条路线的真实TEST结果" src="data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()+'"><figcaption>只比较已冻结模型。Oracle使用真实反馈事后选择，普通模型仅使用推理时可见信息；图的纵轴为'+number(lo,1)+'—'+number(hi,1)+'，并非从0开始。没有绘制训练seed误差条。</figcaption></figure>')
    fullrows=[]
    for b in BRANCHES:
        for r in actual[b]['rows']:fullrows.append([b.split('_')[0],r['population'],r['scenes'],number(r['Base_ePDMS']),number(r['Oracle_ePDMS']),number(r['ordinary_ePDMS']),f"{r['gain']:+.4f}",'/'.join(number(v,3) for v in r['per_noise'])])
    body.append(detail('完整TRAIN／TUNE／TEST与S0—S4',table(['路线','集合','场景','Base','Oracle','普通','增益','五噪声'],fullrows,left=(7,))))
    phase1=[]
    for branch in ['SFT_H50','GRPO_H50']:
        d=read(STAGE1/'stage1'/branch/'acceptance/FULL_RESULTS_V1.json');r=next(x for x in d['rows'] if x['population']=='TEST')
        phase1.append([branch,number(r['Base_ePDMS']),number(r['ordinary_ePDMS']),f"{r['gain']:+.4f}"])
    body.append(detail('第一阶段两条动作头后训练参照（原报告保留）',table(['路线','Base TEST','修复 TEST','额外增益'],phase1,left=(0,))))
    body.append('</section><section id="source"><h2>先等候选出齐，再冻结七个代表</h2>')
    body.append(table(['路线','训练目标与更新范围','正式候选','胜者','源采样','源所选段'],[[b.split('_')[0],LABELS[b],','.join(x['experiment'] for x in chosen[b]['candidates']),chosen[b]['chosen']['experiment'],read(chosen[b]['chosen']['config']['path'])['sampling'],chosen[b]['chosen']['segment']] for b in BRANCHES],left=(1,2)))
    candidates=[]
    for b in BRANCHES:
        for r in chosen[b]['candidates']:
            cfg=read(r['config']['path']);candidates.append([b.split('_')[0],r['experiment'],cfg['kind'],cfg['sampling'],r['segment'],r['completed_updates'],number(r['TRAIN']),number(r['TUNE']),number(r['TEST']),'入选' if r['experiment']==chosen[b]['chosen']['experiment'] else '保留'])
    body.append(detail('全部源候选的完整结果与两级选择口径',table(['路线','候选','监督','采样','所选段','累计更新','TRAIN','TUNE','TEST','状态'],candidates)))
    body.append('<p>H、T、HT的六个LoRA候选共同竞争R6一个名额；R5包含两套正式激活的低学习率／预热配置。没有逐epoch扫描TEST，也没有用修复后的TEST反过来换源模型。</p></section>')
    body.append('<section id="workflow"><h2>每条新Base都走同一条干净流程</h2><div class="flow">完整恢复源模型 → 自己的失败与GT优化 → 自己的D48／K32中心专家 → 真实33候选反馈 → DIRECT3辅助行为 → 六分项选择器 → 一次最终G5</div>')
    body.append(table(['环节','固定方法及其目的'],[
      ['输入与冻结','单前视；恢复真实语言更新、接口和必要的动作头更新。仅复用冻结语言层之前的精确输入，重新得到本代表的post384。构库／修复训练不再更新这个Base。'],
      ['失败及配对','只用真实TRAIN，按自己的S0 ePDMS<70选失败；共享384维偏移，三档约束0.005/0.02/0.1各24步，仅不合格者再40步A64。实际S0>90且联合边际改善>0才纳入。'],
      ['空间与专家','重新拟合配对差分D48；全384维差分方向先聚类K32，再投影。每簇centroid_D0；λ1、原生α2、限幅2D0，Base是零干预，共33候选。'],
      ['离线反馈','完整三集合，33候选×五噪声；保留六分项与相邻EC状态。Oracle按真实联合链求解，不能拼接独立候选分数。先完成原32,768个TRAIN教师索引以尽早训练A3。'],
      ['辅助行为A3','本分支原G初始化、零噪声适配，DIRECT3四轮、global batch32、LR1e−5和原余弦课程，第1/3轮重置优化器。'],
      ['选择器F','相同Nav1初始化与单前视视觉缓存，六分项及原损失，完整TRAIN四轮、batch64；完整TUNE真实混合策略选epoch。'],
      ['普通部署','S0辅助信息为当前场景选一个固定专家，并用于S0—S4评价；部署只运行选定条件下的一次G5，不生成33条完整轨迹后选择，不拼接A3前缀到G5。']
    ],left=(0,1)))
    body.append(detail('每条路线的配对支持、A64增量与尺度',table(['路线','S0失败','初始合格','A64尝试','A64新增','最终配对','D0'],[[b.split('_')[0],actual[b]['failures'],actual[b]['initial_qualified'],actual[b]['A64_attempted'],actual[b]['A64_added'],actual[b]['final_pairs'],number(read(branch_root(b)/'library/COMPLETE.json')['D0'],6)] for b in BRANCHES])))
    body.append(detail('DSW性能验证与正式并发的边界','<p>缓存推理的1／2／4进程面板只支持保留每GPU两进程，四进程未进一步提高吞吐。独立GT优化另做两例TRAIN失败、重复成四项完整24步任务的单卡对照：1／2／4进程稳态约79.24／42.16／34.93秒，候选与所选数组SHA、梯度和评分完全一致。这是冻结Base、每进程独立优化384维请求，不是同卡叠加分布式模型训练；小面板不当作正式16卡吞吐。</p><p>既有R2／R5／R6初始优化任务保留原提交。后续初始阶段及A64使用新版本分片，先经过本分支单卡和实际16卡门；pack4门为64进程／16卡、每cap四步，并严格对比DSW输出。完整优化仍是初始24步、A64四十步，每个样本只处理一次，小A64池减少分片。每条实际任务单、进程数和原始代码SHA保留在模型索引，不以分配卡数或纯填充替代有效算力。</p>'+evidence(ROOT/'acceptance/INFERENCE_CONCURRENCY_DSW_V1.json')+evidence(ROOT/'acceptance/GT_CONCURRENCY_DSW_V1.json')+evidence(ROOT/'resources/GT_PACKING_POLICY_V1.json')))
    body.append(detail('全语言权重的等价加载优化','<p>原训练保留FP32 master，每次前向转换到原BF16。只在冻结后处理阶段，将相同的253个叶参数一次性转成原前向dtype并释放冗余引用：32个TRAIN输入的post384哈希完全相同。单卡两次循环均值约5.94→5.42秒，峰值已分配显存约10.52→5.63 GiB。这是缓存条件下的冻结语言处理测试，不是原图端到端延时，也不是LoRA合并或额外量化。后续新版本缓存仍按各路线自己的DSW输出通过实际16卡门，旧提交保持原版本。</p>'+evidence(ROOT/'acceptance/FULL_LANGUAGE_MATERIALIZATION_DSW_V1.json')))
    body.append(detail('原始记录中IL字段名称的实际含义','<p>复用内核的部分记录仍保留original_IL_G_frozen和fixed IL Base neighbours字面名称；本阶段运行上下文实际绑定各自后训练Base与其完整邻居政策。七条METADATA_SCOPE记录已核对语言、投影、动作头、候选反馈和查询预测来源；保留原始字段，不改写数值以掩盖命名历史。</p>'+''.join(evidence(branch_root(b)/'acceptance/METADATA_SCOPE_V1.json') for b in BRANCHES)))
    body.append('</section><section id="diagnosis"><h2>提高了哪些场景，又误伤了哪些场景？</h2>')
    group=[]
    for b in BRANCHES:
        r=next(x for x in outcomes[b]['rows'] if x['population']=='TEST')
        for g in r['own_base_groups']:group.append([b.split('_')[0],g['group'],g['scenes'],number(g['delta']),number(g['whole_population_contribution'])])
    body.append(table(['路线','各自Base质量组','场景','组内增益','对总体贡献'],group,left=(1,)))
    for b in BRANCHES:
        r=next(x for x in actual[b]['rows'] if x['population']=='TEST');a=next(x for x in outcomes[b]['rows'] if x['population']=='TEST')
        body.append(detail(b.split('_')[0]+'：普通选择、分项与相对原主方法的不确定性',table(['项目','结果'],[
          ['Base选择比例',number(100*r['Base_selected_fraction'],3)+'%'],['相对自身Base的会话区间',' / '.join(number(v) for v in a['gain_given_weights_CI95'])],
          ['相对冻结原主方法的会话区间',' / '.join(number(v) for v in a['versus_frozen_original_repair_CI95'])],
          ['新增／移除零分（场景×噪声）',str(a['zero_added_scene_noises'])+' / '+str(a['zero_removed_scene_noises'])]
        ],left=(0,1))+table(['真实分项','自身Base','修复','变化'],[[name,number(v['own_base'],5),number(v['repair'],5),f"{v['difference']:+.5f}"] for name,v in a['six_components'].items()])+detail('原IL固定质量组（便于横向比较）',table(['组','场景','新Base','修复','额外增益贡献'],[[g['group'],g['scenes'],number(g['own_base']),number(g['own_repair']),number(g['own_repair_gain_population_contribution'])] for g in a['original_IL_fixed_groups']]))))
    behavior_rows=[]
    for b in BRANCHES:
        for r in behavior[b]['rows']:
            behavior_rows.append([b.split('_')[0],r['population'],r['scenes'],number(r['absolute_xy_RMSE_m'],6),number(r['repair_response_xy_RMSE_m'],6),number(r['true_repair_response_RMS_m'],6),number(r['response_error_to_signal'],6)])
    body.append(detail('辅助三步是否恢复了专家造成的行为差别？',table(['路线','集合','场景','候选XY误差m','相对Base响应误差m','真实响应幅度m','误差／响应'],behavior_rows)+'<p>对完整三集合的33候选，与同场景、同S0下真实G5比较。XY误差按两个坐标维度均方后开根；响应误差先各自减去Base轨迹，再对32个非Base候选计算。比值大说明辅助模型的误差相对修复造成的细小行为变化不可忽略；它不是PDMS损失、排序正确率，也不能单独证明最终选择的因果瓶颈。</p>'))
    body.append('<p>会话区间仅描述给定已训练模型的场景不确定性，不包含训练seed波动。六分项是实际候选反馈；它们并不单独等于最终ePDMS，最终分数始终重新组合相邻规划一致性。</p></section>')
    body.append('<section id="cost"><h2>按单套流程记账，而不是只报小网络训练</h2>')
    body.append(table(['路线','源选中前缀卡时','源完整训练卡时','新增修复卡时','完整源训练＋新修复','A3峰值GiB','F峰值GiB'],[[b.split('_')[0],number(costby[b]['source_selected_training_prefix']['allocated_GPU_hours'],2),number(costby[b]['source_complete_training_course']['allocated_GPU_hours'],2),number(costby[b]['added_repair_all_completed_task_cost']['allocated_GPU_hours'],2),number(costby[b]['source_complete_training_plus_added_repair_GPU_hours'],2),number(costby[b]['A3_measured_peak_allocated_GiB'],2),number(costby[b]['F_measured_peak_allocated_GiB'],2)] for b in BRANCHES]))
    body.append(table(['路线','修复A3＋F最终权重前缀卡时','修复A3＋F完整课程卡时'],[[b.split('_')[0],number(costby[b]['repair_selected_training_prefix_allocated_GPU_hours'],3),number(costby[b]['repair_complete_A3_F_selected_attempts_allocated_GPU_hours'],3)] for b in BRANCHES]))
    body.append(table(['路线','A3实测进程CPU核时','F实测进程CPU核时','A3／F实际rank数','各任务预留卡数'],[[b.split('_')[0],number(costby[b]['A3_measured_process_CPU_seconds']/3600,3),number(costby[b]['F_measured_process_CPU_seconds']/3600,3),'16／1',16] for b in BRANCHES]))
    source_evaluation_rows=[]
    source_complete_rows=[]
    for b in BRANCHES:
        c=costby[b];evaluation_gpu=0.;evaluation_cpu=0.
        for population,phases in c['source_validation_and_final_evaluation_separate'].items():
            values=list(phases.values())
            gpu=sum(v['allocated_GPU_hours'] for v in values)
            cpu=sum(v['reserved_CPU_hours'] for v in values)
            evaluation_gpu+=gpu;evaluation_cpu+=cpu
            source_evaluation_rows.append([b.split('_')[0],population,sum(v['tasks'] for v in values),number(gpu,3),number(cpu,3)])
        source_complete_rows.append([b.split('_')[0],number(evaluation_gpu,3),number(evaluation_cpu,3),number(c['source_complete_training_plus_added_repair_GPU_hours']+evaluation_gpu,3)])
    body.append(detail('源模型选模／最终评价也计入账，不能只算参数更新',
        table(['路线','源评价分配卡时','源评价预留CPU核时','源完整训练＋源评价＋新修复卡时'],source_complete_rows)+
        table(['路线','源评价集合','任务数','分配卡时','预留CPU核时'],source_evaluation_rows)+
        '<p>源评价包含这条源运行为完整TUNE选模及最终TRAIN／TEST完成的任务；它与源训练前缀、完整课程分开。合计是分配卡时相加，不是并行日历工期或货币费用，也不包含未记录的公共预训练成本。</p>'))
    body.append('<p>本批复用的F内核实际为单GPU训练，但公共任务预留16卡；A3则有真实16个训练rank。总卡时按实际预留记录，不假装F用了16卡有效计算；CPU核时来自相应进程测量，不等于所有缓存/GT子进程的总CPU耗时。原核心与随机前端新对照的F另有16rank实现，不能混写为本阶段的F实现。</p>')
    body.append('<p>上表新增两列只统计最终有效尝试中的A3与F。选中前缀从任务实际分配到所选权重完成，包含初始化及先前内联验证；并非纯更新耗时或事先知道最优停止点。被自然到期截断的旧尝试仍计入各路线的新增修复总账，未运行的被替代后继不计卡时。原任务与恢复任务、云端终态证据保留，不能把后来人工resolve的时刻当作GPU仍在运行。</p>')
    body.append('<p class="note">小网络的参数更新便宜，不等于整条方法的冷启动成本一定更低。本批新增反馈同时覆盖TRAIN／TUNE／TEST、普通选择验收和Oracle诊断；这些混合分片没有逐集合独立计时，因此保留整项实测成本，不按样本数强行摊成“训练成本”。比较低更新成本、完整选模成本和全流程准备成本时必须分别说明；不能拿A3＋F一列与对照完整训练或整个探索账直接比。</p>')
    for b in BRANCHES:
        body.append(detail(b.split('_')[0]+'：构库、标签、缓存、训练与评价逐项成本',table(['阶段','任务数','分配卡时','预留CPU核时','任务墙钟之和h'],[[k,v['tasks'],number(v['allocated_GPU_hours'],3),number(v['reserved_CPU_hours'],3),number(v['task_wall_seconds_sum']/3600,3)] for k,v in costby[b]['added_stages'].items()],left=(0,))))
    body.append('<p class="note">源模型前缀是权重的真实训练谱系，不是事先知道最优停止点的成本。新增F任务含内联验证及最终评价，不能冒充纯更新耗时；原有专家教师、冻结输入和预训练资产分别标为依赖与复用。卡时是资源分配时间，不是利用率或货币账单；并行任务时长之和不是日历工期。用户授权的空档与最终资源利用率恢复填充属于独立非科研任务，另账，不计方法训练，也不用于有效科研算力的论证。历史优先填充保持记录，最后按新空档策略收尾。</p></section>')
    resource_rows=[]
    for row in resources['rows']:
        u=row['utilization']
        ending=row['ending']
        resource_rows.append([row['job'],row['group'],number(u['util_low'],3)+'% — '+number(u['util_high'],3)+'%',number(u['coverage'],3)+'%',ending,'达到' if row['actual_individual75_met'] else ('未达到（自然／外部终止）' if row['terminal'] else '阶段未达；继续使用')])
    under=resources['natural_or_external_under75_jobs']
    body.append(detail('资源按实例统计；科研交付与共享节点释放分开',table(['实例','资源批次','全占卡平均区间','指标覆盖','终止方式','各自75%目标'],resource_rows,left=(0,))+
        '<p>旧六实例与替补两实例均从各自实际占卡开始统计，排队不计，环境准备和保留时间计入，不能相互抵消。主动释放仍须通过各自75%与发布延迟／停机余量门；本次快照中的替补节点尚未释放。若实例自然到期时仍不足75%，仍如实记为未达目标，不能冒充主动达标释放。自然／外部终止且未达标实例数：'+str(len(under))+'。</p><p>平台指标包括用户授权的空档填充，它不代表有效科研计算或方法效率。截至快照时刻非科研填充分配GPU卡时（非终账）：'+number(extra_cost['allocated_GPU_hours'],3)+'，不计任何模型训练成本。旧六实例已终止；替补两实例继续执行用户新授权的第16批S2-48—51，表中是带时间的中途快照，非最终利用率。其排队／未接入的后继不计入本快照。原失败与恢复记录保留。</p>'+evidence(ROOT/'acceptance/RESOURCE_STAGE_SNAPSHOT_V1.json')+evidence(ROOT/'analysis/NONRESEARCH_AUXILIARY_COSTS_SNAPSHOT_V4.json')))
    body.append('<p class="note">资源收尾的历史限制：旧填充守门曾使用未扣除系统预留的CPU数量，导致32核CPU合并期间错判144核正式任务仍可启动，漏掉部分GPU空档填充。2026-11-12 23:13 UTC已修正为公共队列的实际绑定资源，科研脚本与数学结果未改。旧利用率原样保留，不回填、也不借新节点补偿旧节点。</p>'+evidence(ROOT/'auxiliary_gpu_fill_v1/acceptance/EFFECTIVE_BINDING_RESOURCES_GUARD_DSW_V1.json'))
    body.append('</section>')
    body.append('<section id="reproduce"><h2>复现入口与结论边界</h2><p>完整模型索引保留源语言权重与配置、本分支原生G、post384身份、新专家、A3、F及其实际所选epoch。它是可追溯组装索引，不是脱离原IL／DrivoR资产即可加载的合并模型。</p>')
    body.append(evidence(ROOT/'manifests/FINAL_MODELS_V7.json')+evidence(ROOT/'manifests/ROUTE_REPRESENTATIVES_V1.json')+evidence(ROOT/'analysis/PER_ROUTE_COSTS_V2.json'))
    body.append(detail('完整源模型及工作流索引（路径与SHA）','<pre>'+escape(json.dumps(model_index,ensure_ascii=False,indent=2))+'</pre>'))
    body.append('<ul><li>本批检验固定后训练代表与同一修复流程的互补性，不保证穷尽每条路线修复后的最优配置。</li><li>H/T/HT来源已经使用过原专家教师，应称为蒸馏后的剩余修复空间；不能包装成完全独立于原教师的迁移。</li><li>输入与数学身份一致才复用缓存；更新语言输出或换库后，旧条件、反馈与联合分数均不复用。</li><li>本阶段没有额外navhard、HUGSIM或新权重原图端到端计时；不能用旧权重时延冒充本批实测。</li><li>原正式主结果和第一阶段报告保留，本批最高单模型观察不自动替换论文主方法。</li></ul></section>')
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:#183043;background:#f2f6fa;font-family:system-ui,"Microsoft YaHei",sans-serif;line-height:1.75}nav{position:fixed;top:30px;left:22px;width:190px;padding:22px;background:white;border-radius:12px;box-shadow:0 3px 20px #14334712}nav a{display:block;color:#28647c;text-decoration:none;padding:7px 0}main{max-width:1320px;margin:30px 32px 80px 236px}header{padding:34px;background:#123c50;color:white;border-radius:14px}.eyebrow{letter-spacing:.12em;color:#a9d7e5}h1{font-size:30px;margin:8px 0}h2{font-size:23px;margin:0 0 16px;color:#16556d}section{background:white;padding:28px;margin:22px 0;border-radius:12px;border:1px solid #e0e9f0;scroll-margin-top:18px}.table{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px;margin:16px 0}th,td{text-align:center;padding:10px;border-bottom:1px solid #e1e9ee;vertical-align:top}th{background:#eaf3f7;color:#164b62}.left{text-align:left}tbody tr:nth-child(even){background:#f8fbfd}details{margin:16px 0;border:1px solid #dbe6ee;border-radius:8px;padding:12px 16px}summary{cursor:pointer;color:#1c6076;font-weight:600}.note{padding:16px 20px;background:#fff7e9;border-left:4px solid #d9a447}.flow{padding:22px;background:#eaf4f7;color:#17556b;border-radius:10px;font-size:17px;font-weight:600}figure{margin:24px 0}img{display:block;width:100%;height:auto}figcaption,.evidence{font-size:12px;color:#5a7080;overflow-wrap:anywhere}pre{font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fa;padding:14px}footer{font-size:12px;color:#6b7e8c}@media(max-width:1000px){nav{position:static;width:auto;margin:15px}nav a{display:inline-block;margin-right:15px}main{margin:15px}section{padding:18px}}'''
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第19批第二阶段：七类后训练代表的表征修复</title><style>'+css+'</style><nav><strong>七类Base的修复重建</strong>'+''.join('<a href="#'+k+'">'+label+'</a>' for k,label in nav)+'</nav><main>'+''.join(body)+'<footer>证据生成：'+escape(stamp())+' · 第19批第二阶段独立报告 · 单训练seed／五动作噪声</footer></main></html>'
    path=out/'stage2_route_representatives_repair.html';path.write_text(document)
    save(ROOT/'acceptance/REPORT_STAGED_V7.json',dict(status='STAGED_FOR_INDEPENDENT_NUMERIC_SOURCE_LINK_AND_VISUAL_QA',report=ref(path),figure=ref(png),models=7,
        model_index=ref(ROOT/'manifests/FINAL_MODELS_V7.json'),all_sources_and_costs_required=True,resource_closeout=ref(ROOT/'acceptance/RESOURCE_STAGE_SNAPSHOT_V1.json'),time=stamp()))
    print('B19_S2_REPORT_STAGED',str(path),flush=True)

if __name__=='__main__':main()
