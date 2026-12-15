"""Report section builders for the final user scope; no writes on import.

Render only after the compute-scope audit has passed (or explicit resource
expiry closeout).  These replace stale ALL12 and K8-main prose, not experiments.
"""
from b13_common import *
from b13_report import table, e
from b13_finalize_reports import bounds, detail, f, signed


def evidence(paths):
    return detail('复查入口', table(['证据', 'SHA256'], [[str(p), sha(p)] for p in paths]))


def main_rows(model):
    return {r['population']: r for r in model['rows'] if r.get('main', True)}


def il_v1():
    base=ROOT/'stage4_il_v1_clean';wf=base/'workflow'
    grid=read(wf/'USER_GRID_FINAL_ACCEPTANCE.json');main=read(wf/'MAIN_SELECTION.json')
    contender=read(wf/'USER_COMPETITOR_SELECTION.json');pairs=read(base/'pairs/FINAL_ACCEPTANCE.json')
    assert grid['status']=='PASS_B13_USER_IL_V1_FINAL_GRID' and len(grid['models'])==13
    assert not main['uses_TEST'] and contender['uses_TEST']
    first=read(wf/'K8_FIRST_SEED_ACCEPTANCE_USER_V1.json')['models']
    large=ROOT/'stage8_multi_experts/IL_v1/run_v1/workflow'
    first += read(large/'FIRST_SEED_ACCEPTANCE.json')['models']
    first_table=[]
    for model in first:
        rr=main_rows(model);test=rr['TEST']
        first_table.append([model['K'],model['dose'],model['seed'],model['epoch'],
            *[f(rr[p]['PDMS']) for p in ['TRAIN','TUNE','TEST']],signed(test['delta']),f(test['Oracle_PDMS'])])
    repeated=[];individual=[]
    for group in main['groups']:
        test=group['statistics']['TEST']
        repeated.append([group['K'],group['dose'],*[f(group['statistics'][p]['mean']) for p in ['TRAIN','TUNE','TEST']],
            f(test['training_seed_SD']),signed(test['delta']),f(test['Oracle_PDMS'])])
        for model in group['models']:
            rr=main_rows(model)
            individual.append([model['K'],model['dose'],model['seed'],model['epoch'],*[f(rr[p]['PDMS']) for p in ['TRAIN','TUNE','TEST']]])
    test=main['statistics']['TEST'];best=grid['best_TEST'];highest=grid['best_observation']
    descriptive=read(ROOT/'resources/FINAL_IL_V1_SESSION_AND_SCORE_BAND_STATS.json')
    intervals=table(['K','λ','TEST ΔBase','会话配对95%区间','相对已选K8'],[[r['K'],r['dose'],signed(r['delta_Base']),str([round(v,4) for v in r['delta_Base_session95CI']]),signed(r['delta_selected_K8'])] for r in descriptive['rows']])
    intervals+=f'<p>按{descriptive["sessions"]}个采集会话整组重采样{descriptive["bootstrap_resamples"]}次；区间以已经训练出的三套模型为条件，不是训练种子置信区间，未做多重比较校正。不同K使用各自验证选出的力度和专家，因此相对K8的变化是已选完整工作流的比较，不是纯K效应。</p>'
    bands=table(['K','Base五噪声分组','场景','组内ΔBase','对总分贡献'],[[r['K'],b['group'],b['scenes'],signed(b['mean_delta']),signed(b['overall_contribution'])] for r in descriptive['rows'] for b in r['Base_score_bands']])
    trigger=best>92.
    conditional=('<p>最高合规普通观察超过92，按用户条件进入核心工作流竞争；先完成多专家与开销，再以冻结的自身原生专家库开展端到端消融，另文交付。不能用另建E1库替代它的基准。</p>' if trigger else
        '<p>最高合规普通观察未超过92，因此没有触发IL／v1.1的条件消融。K16和K32仍按最新要求完整完成，不把未触发的实验写成负面结果。原RL核心工作流及其92.4074主指标保持不变。</p>')
    return [
        ('结论与定位',f'<p>从官方IL出发、仅用真实数据和官方PDMS，完整重建同场景配对、D48修复专家、三步辅助行为预测与单前视选择。按完整TUNE重复结果确定K{main["K"]}／λ{main["dose"]}，TEST三种子均值为<b>{test["mean"]:.4f}</b>，IL Base为{test["Base_PDMS"]:.4f}，增益<b>{test["delta"]:+.4f}</b>。</p>'
            f'<p>全部声明候选中最高单模型观察为<b>{best:.4f}</b>，来自K{highest["K"]}／λ{highest["dose"]}／{highest["seed"]}／E{highest["epoch"]}。最高观察与三种子验证主结果分别报告。</p>'),
        ('为什么重新取得配对','<p>IL与RL的内部起点不同，PDMS与ePDMS的高质量条件也不同。本轮不搬用旧RL或IL／v2优化端点；仅复用同一官方IL、同一PDMS下已完成的871个初始优化记录，另外3666个场景补算。所有入选端点都由该IL动作头实际生成轨迹并通过官方PDMS验收。</p>'
            +table(['当前S0失败','最终高质量配对','加强搜索新增合格'],[[pairs['failures'],pairs['qualified'],pairs['A64_added_qualified']]])
            +'<p>以上是训练侧特权构库资产，不是普通模型得分；只在TRAIN拟合配对、空间、分组和专家。</p>'),
        ('比较哪些工作流','<p>K8比较λ＝1／1.5／2，K16和K32仅比较λ＝1／1.5。每库使用自己的真实候选反馈，A从原IL动作头及零适配开始，评分交互与六分项头从原生DrivoR开始，均按直接三步正式课程训练。每个K先按完整TUNE选择力度，再补另两个训练种子。</p>'
            +table(['K','λ','训练seed','TUNE主轮','TRAIN','TUNE','TEST','TEST ΔBase','TEST Oracle'],first_table)
            +'<p>Oracle先对各候选S0—S4求均分，再事后选一个候选；普通模型只根据S0可见信息选择一个，并把同一选择沿用到S0—S4。两者不能混写。大K按各簇独立选算子，不做组合穷举；因此应结合实际构库协议解释K的变化。</p>'),
        ('必要重复与主权重',table(['K','λ','TRAIN均值','TUNE均值','TEST均值','TEST seed SD','TEST ΔBase','TEST Oracle'],repeated)
            +detail('九个重复组单模型与各自完整验证主轮次',table(['K','λ','训练seed','主轮','TRAIN','TUNE','TEST'],individual))
            +intervals+detail('失败、中间和高分场景各贡献多少',bands)
            +'<p>跨K主配置按三种子TUNE均值选定，代表训练种子也按TUNE选定。另有用户要求的TEST最高观察／接近时偏向较少专家的竞争候选记录；它明确使用TEST，不能改写成验证集自然选中。</p>'+bounds()),
        ('竞争条件与解释范围',conditional+'<p>较低Base带来更大的可修复空间，但修复后的绝对分数和增益都要报告。候选库有高分答案，不等于普通模型能恢复全部上限；本批不以未达到92为理由新增无关架构或搜索网格。</p>'
            +evidence([wf/'USER_GRID_FINAL_ACCEPTANCE.json',wf/'MAIN_SELECTION.json',wf/'USER_COMPETITOR_SELECTION.json',wf/'REPORTING_ROLES_ACCEPTANCE.json',base/'pairs/FINAL_ACCEPTANCE.json',large/'FINAL_ACCEPTANCE.json']))]


def multi():
    overview=[];first_rows=[];repeated=[];oracle_rows=[];cost_rows=[];sources=[]
    for branch in ['RL_v1','IL_v2','IL_v1']:
        base=ROOT/'stage8_multi_experts'/branch/'run_v1';wf=base/'workflow'
        done=read(wf/'FINAL_ACCEPTANCE.json');first=read(wf/'FIRST_SEED_ACCEPTANCE.json')
        high=read(wf/'HIGHEST_TEST_OBSERVATION_USER_V1.json')
        assert done['status']=='PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS'
        metric='ePDMS' if branch=='IL_v2' else 'PDMS'
        overview.append([branch,metric,high['model']['K'],high['model']['dose'],high['model']['seed'],high['model']['epoch'],f(high['TEST_score'])])
        for m in first['models']:
            rr=main_rows(m)
            first_rows.append([branch,m['K'],m['dose'],m['seed'],m['epoch'],*[f(rr[p][metric]) for p in ['TRAIN','TUNE','TEST']]])
        for group in done['groups']:
            for pop,r in group['statistics'].items():
                repeated.append([branch,group['K'],group['dose'],pop,f(r['mean']),f(r['training_seed_SD']),signed(r['delta'])])
        for m in first['models']:
            feedback_rows=main_rows(m)
            if branch=='IL_v2':
                number=0 if m['dose']==1. else 1
                feedback=read(base/f'full_feedback/v1/K{m["K"]}/merged/v1/L{number}/COMPLETE.json')
                feedback_rows={r['population']:r for r in feedback['rows'] if r['population'] in ['TRAIN','TUNE','TEST']}
            for pop,r in feedback_rows.items():
                oracle_rows.append([branch,m['K'],m['dose'],pop,f(r['Oracle_'+metric])])
        cost=read(ROOT/f'stage8_multi_experts/{branch}/deployment_highest_v3/ACCEPTANCE.json')
        assert cost['status']=='PASS_B13_HIGHEST_MULTIK_RAW_COST'
        for r in cost['records']:
            label='IL Base（同权重复用）' if branch=='IL_v1' and r['name']=='IL_v2_BASE' else r['name']
            cost_rows.append([branch,label,f(r['latency_ms']['P50']),f(r['latency_ms']['P95']),
                signed(r.get('additional_P50_ms',0.)),f(r.get('P50_factor_vs_own_Base',1.)),f(r['peak_allocated_GiB']),f(r['peak_reserved_GiB'])])
        sources += [wf/'FIRST_SEED_ACCEPTANCE.json',wf/'FINAL_ACCEPTANCE.json',wf/'HIGHEST_TEST_OBSERVATION_USER_V1.json',
            ROOT/f'stage8_multi_experts/{branch}/deployment_highest_v3/ACCEPTANCE.json']
    hardpath=ROOT/'stage8_multi_experts/IL_v2/run_v1/navhard_highest_v2/ACCEPTANCE.json';hard=read(hardpath)
    extra_path=ROOT/'resources/K32_A_PREPARATION_EXTRA_COST_FINAL.json';extra=read(extra_path)
    extra_note=detail('串行依赖空档的提前准备与实际额外成本',
        '<p>IL／v1 K32首种子尚未确定力度时，用低优先级提前训练两档已声明力度的后两seed辅助模型，并保存未评分预测；仅完整TUNE选中的一档进入F/H和正式TEST模型比较。未入选的两个辅助模型没有被包装成额外普通候选，但它们的实际计算不能省略。</p>'
        +table(['未入选A数量','额外教师曝光','额外候选行为预测','额外分配GPU小时'],[[extra['unselected_A_models'],extra['unselected_extra_teacher_exposures'],extra['unselected_extra_predicted_scene_candidate_pairs'],f(extra['unselected_extra_allocated_GPU_hours'])]])
        +'<p>GPU小时按任务占用卡数×实际运行墙钟时间计算，不是设备利用率积分。保留所有准备权重及来源，普通科学比较仍为原定13个IL／v1模型；没有为未入选准备增加F/H或TEST选模。</p>')
    return [
        ('研究问题与最高观察','<p>扩大专家数，检验能否同时提高修复库上限与普通选择成绩。各分支仅探索K16／32和λ1／1.5，首种子完整TUNE确定每个K的力度，再各补两个训练种子。已有小K核心报告保持冻结；多专家作为独立扩展汇报。</p>'
            +table(['分支','指标','最高观察K','λ','训练seed','主轮','TEST'],overview)
            +'<p>本表依用户要求展示TEST最高观察，epoch仍由各模型完整TUNE确定。它不是三种子平均，也不能称未使用TEST选出的新正式主结果。</p>'),
        ('如何构库与训练','<p>使用各自同模型、同指标的干净配对。各簇独立拟合、独立选择历史有入选记录的算子；RL优先中心方向与MLP，IL／v2优先中心方向。会话留出检查组内真实修复与其他簇、正常样本损伤，保留完整交叉矩阵；不做大K组合穷举或小K匹配检查。</p><p>候选改变后重新生成自身真实反馈、从声明初始化训练三步辅助和单前视联合评分。所有模型完整评价TRAIN／TUNE／TEST。RL大K仍使用完整Token RMS；但原核心K8采用INNER／CAL，而大K采用会话五折与逐簇选择，因此不是只改变专家数量的单变量因果实验。</p>'),
        ('完整普通评价',table(['分支','K','λ','人口','三seed均值','seed SD','Δ对应Base'],repeated)
            +detail('全部首训练seed，含未进入重复的另一力度',table(['分支','K','λ','训练seed','主轮','TRAIN','TUNE','TEST'],first_rows))
            +bounds('PDMS／ePDMS，各分支分别计算')),
        ('库的上限',detail('全部库与三人口的场景固定Oracle',table(['分支','K','λ','人口','Oracle'],oracle_rows))
            +'<p>更大的库可能增加高分选项，也可能增加误选机会；Oracle改善不能代替普通选择改善。v2采用官方相邻关系和EC的联合政策聚合，不把逐场景条件分数简单均值当成完整ePDMS。</p>'),
        ('最高观察的部署与两阶段迁移',table(['分支','策略','P50 ms','P95 ms','相对Base ms','相对Base倍数','峰值分配GiB','峰值预留GiB'],cost_rows)
            +'<p>仅测每分支最高观察的代表，128个原图场景、充分暖机、五次重复、batch1单卡。每次重新预处理和计算两套视觉，所有候选联合评分，最终只执行选中的原动作头；辅助预测不作为原动作头前缀。分段耗时及并行重叠见原回执，不能将分段中位数相加当端到端时延。IL／v1与IL／v2的Base计时仅在核实同原始权重、同输入面板后复用。</p>'
            +table(['迁移','组数','观测','IL Base','最高观察方法','变化'],[['IL／v2 navhard',hard['groups'],hard['observations'],f(hard['IL_Base_ePDMS']),f(hard['ePDMS']),signed(hard['delta'])]])
            +'<p>两阶段仅对单阶段最高观察的大K模型独立迁移，不在navhard选模。正式小K主结果仍采用K10／λ1.5、20261028／E4，其38.8995与这里不是同一权重。</p>'
            +extra_note+evidence(sources+[hardpath,extra_path,ROOT/'resources/RL_MULTIK_SOURCE_PROTOCOL_AUDIT_20261104.json']))]


def native_space():
    base=ROOT/'stage3d_native_core_space_v1';done=read(base/'FINAL_ACCEPTANCE.json')
    assert done['models']==15 and abs(done['formal_core']['TEST']-92.4073918466)<1e-8
    rows=[]
    for library in done['libraries']:
        for pop,r in library['statistics'].items():
            rows.append([library['library'],pop,f(r['Oracle']),f(r['mean']),f(r['seed_SD']),signed(r['delta_Base']),signed(r['delta_formal_core'])])
    comparisons=[[r['control'],signed(r['new_minus_formal_core']),str([round(v,4) for v in r['session95CI']])] for r in done['comparisons']]
    cost=read(base/'ONLINE_REPAIR_KERNEL_COST.json')
    fixed=read(ROOT/'stage3_ablations/end_to_end/FINAL_ACCEPTANCE.json')['libraries']['R6_FIXED_NATIVE_CLUSTERS']['statistics']
    fixed_note=detail('附列全固定R6参照，帮助区分算子结构影响',
        table(['人口','正式混合算子核心','同原生簇的固定R6','三个独立随机384库均值'],[[pop,f(done['formal_core'][pop]),f(fixed[pop]['mean']),f(sum(lib['statistics'][pop]['mean'] for lib in done['libraries'] if lib['library'].startswith('INDEPENDENT_RANDOM384'))/3)] for pop in ['TRAIN','TUNE','TEST']])
        +'<p>R6将原生同簇条件算子换成固定中心方向，三个训练seed已经完成；这里整体复用。它只作附加参照，正式主比较始终是92.4074的原生核心，不用R6替代。</p>')
    return [
        ('最直接的结论','<p>在正式原生D48／K8／λ1.5工作流下，扩大到D64没有显示明确增益；取消投影的全384维略低，但仍明显高于Base。独立随机384维固定偏置的普通收益显著较弱，说明专家方向不能仅靠任意扰动替代。</p>'
            +table(['对照','相对正式D48的TEST分差','会话配对95%区间'],comparisons)
            +'<p>区间描述现有已训练模型在采集会话上的差异，未校正多重比较；训练种子波动另列。随机偏置与混合条件算子的结构也不同，不能把其全部损失仅归因为子空间。</p>'),
        ('什么保持不变',table(['环节','固定条件'],[
            ['正式基准','原生D48/K8/λ1.5/直接三步；三seed TEST均值92.4074'],
            ['配对与分组','同1807个真实TRAIN配对、相同表征提取和Token汇聚；复用全384维差分方向K8簇成员'],
            ['归一化与选择','完整Token RMS和原生INNER/CAL后重拟合协议；中心方向与MLP菜单'],
            ['幅度与训练','修复量与限幅同乘λ1.5；自身真实反馈、同声明初始化、A与F/H各四轮'],
            ['D64／全维','只按各自保留空间拟合，MLP分别64→128→64和384→256→384'],
            ['随机384','每构库seed独立8个固定随机单位方向；只按固定方向专家的物理RMS定标，不搬运原坐标或夹角']])
            +'<p>三组独立随机库各三训练seed，D64与全维各三训练seed，共15个模型。没有选择最好的随机库。空间变化同时配套了算子容量，明确属于空间及其配套算子的比较。</p>'),
        ('完整人口：库与普通模型',table(['对照','人口','Oracle','普通三seed均值','seed SD','ΔBase','Δ正式核心'],rows)
            +fixed_note+'<p>TRAIN为拟合与训练回测，TUNE参与选模；三者并列，避免仅凭训练Oracle判断可泛化性。每个普通模型只依据S0选择一个专家并用于全部五噪声。</p>'+bounds()),
        ('共享规律与过拟合的解释','<p>维度越高既可能保留更多有效变化，也可能让每簇有限样本更难支撑共享映射。因此保留组内拟合、会话留出、物理384维残差RMS以及投影内外误差分解；坐标误差只作解释，最终以真实Oracle和普通PDMS为准。当前结果支持保留D48这一简洁配置，不证明所有全维算子或更大预算都无效。</p>'
            +detail('协议、参数与独立复核',evidence([base/'PROTOCOL_DIFFERENCE_LEDGER.json',base/'FINAL_BANK_CONFIGURATION_EQUIVALENCE.json',base/'ALL_FIVE_LIBRARY_FULL_ORACLE_AUDIT.json',base/'FINAL_NUMERIC_AUDIT.json']))),
        ('修复向量的CPU参考成本',table(['方案','维度','条件参数量','P50 ms','P95 ms'],[[r['library'],r['rank'],r['conditional_parameters'],f(r['P50_ms']),f(r['P95_ms'])] for r in cost['records']])
            +'<p>同128个已加载的真实接口输入、单线程CPU、32次暖机及五次重复。只测汇聚、投影、算子和限幅，不含原图、视觉／VLM、辅助预测或最终动作；不能冒充原图端到端时延。</p>'
            +evidence([base/'FINAL_ACCEPTANCE.json',base/'FINAL_DELIVERY.json',base/'ONLINE_REPAIR_KERNEL_COST.json']))]


def legacy_space():
    base=ROOT/'stage3c_space_end_to_end';done=read(base/'FINAL_ACCEPTANCE.json');rows=[]
    for library in done['libraries']:
        for pop,r in library['statistics'].items():
            rows.append([library['library'],pop,f(r['Oracle']),f(r['mean']),f(r['training_seed_SD']),signed(r['delta'])])
    return [
        ('这部分怎样使用','<p>本页保留早期E1匹配配方下的空间探索，作为辅助证据。该配方使用pooled RMS和会话五折筛选；其D48基准92.2046不是正式原生核心92.4074。后续已另行完成直接对比正式核心的纠偏D64／全维／独立随机偏置实验。</p><p>本页随机朝向把原专家相同的修复坐标搬到随机384维空间，仍保留专家间结构和逐场景变化；它与后来独立生成八个随机固定偏置严格不同。</p>'),
        ('完整普通结果',table(['库','人口','Oracle','三seed均值','seed SD','ΔBase'],rows)+bounds()),
        ('配对差分、投影与泛化','<p>D64及全维没有在该匹配配方中显示清晰的普通优势；随机整体朝向则明显损失修复库能力和普通收益。不同配方不能混合成一张严格单变量表。组内拟合／会话留出误差、OOF行为、投影误差分解均保留，用于辅助分析有限配对下共享修复规律的泛化。</p>'
            +evidence([base/'FINAL_ACCEPTANCE.json',base/'ALL_THREE_DIMENSION_ORACLE_AUDIT.json',base/'generalization_audit_v1/COMPLETE.json',base/'projection_error_decomposition_v1/COMPLETE.json']))]


def selection_bridge():
    base=ROOT/'stage3_selector_control';light=read(base/'ACCEPTANCE.json');delivery=read(base/'FINAL_DELIVERY.json')
    core=read(ROOT/'stage2_strength/ACCEPTANCE.json');rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        r=light['statistics'][pop];main=next(x for x in core['summary'] if x['dose']=='L15' and x['population']==pop)
        rows.append([pop,f(r['mean']),f(r['SD']),f(main['PDMS_mean']),signed(r['mean']-main['PDMS_mean'])])
    perf=delivery['performance'];coreperf=read(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json')['records'][1]
    return [
        ('为什么保留三步辅助','<p>在相同正式原生D48／K8／λ1.5库、完整数据和自身真实反馈下，轻量内部读出TEST三seed均值为90.5475，三步辅助正式方法为92.4074。当前实现中，显式估计动作头行为对兑现修复收益有明显价值。</p>'
            +table(['人口','轻量均值','轻量seed SD','三步辅助均值','轻量−三步'],rows)),
        ('对照实际改变什么','<p>轻量分支通过两个注意力读取块从候选内部状态与原动作条件构造行为摘要，不调用辅助DiT；三步分支从原动作头初始化，按2＋2＋1的课程估计原五步行为。两者使用同一原生专家、训练人口、最终评分结构和完整TUNE选模；轻量分支学习率等必要配套配置有差异，因此这是两套实现的对照，不是只删除三次调用的单变量证明。</p><p>两者最终都只执行选中条件的原动作头，不在线生成九条原G轨迹，不使用E1替代正式核心基准。</p>'+bounds()),
        ('可验证的原图参考成本',table(['实现','P50 ms','P95 ms','峰值分配GiB','峰值预留GiB'],[[name,f(r['latency_ms']['P50']),f(r['latency_ms']['P95']),f(r['peak_allocated_GiB']),f(r['peak_reserved_GiB'])] for name,r in [('轻量严格串行',perf),('正式三步辅助',coreperf)]])
            +'<p>轻量模型的候选预测计算更少，但验收通过的实现使用严格串行，而三步正式实现有特征共享和流水重叠；因此本次端到端测量并没有显示轻量路线更快。优化版曾出现近似并列时的选择翻转，未通过一致性门，保留失败记录后回退严格串行，没有为速度放宽选择要求。</p><p>同128原图场景、batch1、充分暖机及五次重复，计入预处理和两套视觉。分段与重叠分别报告；参考性能受实现影响，不宣称任意轻量网络必然比三步更慢。</p>'
            +evidence([base/'ACCEPTANCE.json',base/'FINAL_DELIVERY.json',ROOT/'resources/SELECTOR_CONTROL_OFFICIAL_CORE_BASELINE_REAUDIT.json',base/'deployment_serial_v2/formal/RL_LIGHT_K8_L15/ACCEPTANCE.json']))]


def front_end():
    base=ROOT/'stage3_ablations';done=read(base/'end_to_end/FINAL_ACCEPTANCE.json')
    assert done['all_required_repeats_complete'] and done['all_full_TRAIN_TUNE_TEST']
    rows=[]
    for name,item in done['libraries'].items():
        for pop,r in item['statistics'].items():
            test=next(v for v in item['models'][0]['rows'] if v['population']==pop)
            rows.append([name,pop,f(r['mean']),f(r['training_seed_SD']),f(test['Oracle_PDMS']),signed(r['mean']-test['Base_PDMS'])])
    keys=['E2_RANDOM_GROUPS','E3_SHUFFLED_PAIRS','E4_RANDOM_D48','R6_FIXED_NATIVE_CLUSTERS']
    contrasts=[r for r in done['contrasts'] if r['population']=='TEST' and r['other'] in keys]
    compress=read(base/'TEACHER_COMPRESSION/ACCEPTANCE.json')
    compression_rows=[[r['arm'],r['scenes'],f(r['PDMS']),signed(r['gain']),f'{100*r["retained_full_teacher_gain"]:.2f}%'] for r in compress['rows']]
    pair=read(base/'PAIRING_CONTROL/ACCEPTANCE.json');pair_rows=[[r['population'],r['name'],f(r['Oracle_PDMS']),signed(r['forced_mean_expert_delta'])] for r in pair['rows']]
    orient=read(base/'SPACE_ORIENTATION/ACCEPTANCE.json');orient_rows=[[r['population'],r['rotation'],f(r['matched_original_Oracle']),f(r['random_space_Oracle'])] for r in orient['rows']]
    coverage=read(base/'EXPERT_COVERAGE/ACCEPTANCE.json');coverage_rows=[]
    for item in coverage['fixed_subsets']:
        for r in item['rows']:coverage_rows.append([item['nonBase_experts'],r['population'],f(r['Oracle_PDMS']),signed(r['delta'])])
    return [
        ('前端是否有实质贡献','<p>共享有效空间内的结构方向、条件算子和干净配对确实影响可修复能力；其中一部分差异也能兑现为普通收益。固定方向参照比同D48随机方向平均高0.3254 PDMS；将原生同簇的两个条件MLP换成固定方向，普通均值下降0.1112。</p><p>正确配对和方向分组的普通均值优势各约0.19分，低于它们的Oracle优势；会话配对区间仍含零。因此有支持性信号，但不宣称这些普通收益已在新会话上稳定确立。</p>'
            +table(['参考','对照','TEST普通分差','会话配对95%区间'],[[r['reference'],r['other'],signed(r['ordinary_PDMS_difference']),str([round(v,4) for v in r['descriptive_session_bootstrap95CI']])] for r in contrasts])),
        ('两类基准必须分清',table(['基准','用途与边界'],[
            ['正式原生核心92.4074','原生完整Token RMS、INNER/CAL、六中心方向＋两MLP；R6同簇固定化直接对比它'],
            ['旧E1匹配库92.2046','为控制算子菜单而重新构库，采用pooled RMS与会话五折；E2／E3与它比较'],
            ['E4随机D48','仍使用从GT配对学到的有效D48；主要与全固定R6比较，不是随机全384空间'],
            ['纠偏空间消融','另文直接对比正式核心的D64、全384、独立随机384固定偏置，不能与旧E1合并解释']])
            +'<p>三个随机分组、三个乱配和三个D48随机方向库全部保留，每库三个训练seed；E1与R6也各三个，共11库、33模型和99组完整人口评价。每库均使用自己的真实反馈，从相同声明起点重训，不沿用旧选择器。</p>'),
        ('完整普通评价',detail('全部库、训练种子均值和完整人口分数',table(['库','人口','三seed均值','训练seed SD','Oracle','ΔBase'],rows))
            +'<p>随机构库差异与同库训练差异分别统计，不把九个模型当九个独立构库seed，也不只挑最好随机库。</p>'+bounds()),
        ('先确认库有没有好答案',detail('同场景教师压缩：全部1807配对的会话留出结果',table(['教师形式','配对数','五噪声PDMS','相对Base','保留完整教师收益'],compression_rows)
            +'<p>各空间拟合排除评价场景所在会话。教师状态在S0确定后固定迁移到S0—S4，所报全部配对不按投影后成功再次筛选；以上为特权反事实，不是可部署模型成绩。</p>')
            +detail('原专家结构整体随机转向：与独立随机偏置不同',table(['人口','随机朝向seed','原库Oracle','随机朝向Oracle'],orient_rows))
            +detail('正确／跨会话乱配的固定方向行为对照',table(['人口','配对条件','Oracle','强制各专家均匀使用的ΔBase'],pair_rows))
            +detail('专家覆盖：只看训练侧确定的小库Oracle',table(['非Base专家数','人口','Oracle','ΔBase'],coverage_rows)
            +'<p>小库只按TRAIN确定槽位，未重新训练或联合重评普通评分器，不能把这些Oracle或少候选数量当在线小库成绩及低延迟证据。</p>')),
        ('结论范围与复查','<p>这些实验将“有没有有效修法”与“能否正确使用”分开，支持继续以配对差分与少量共享专家作为方法前端。普通效果没有同步恢复全部Oracle差距，也可能受选择侧共同瓶颈限制；没有证据把某个未显著对照推广为整条路线无效。</p>'
            +evidence([base/'FINAL_ACCEPTANCE.json',base/'FINAL_NUMERIC_AUDIT.json',base/'end_to_end/FINAL_ACCEPTANCE.json',*[base/name/'ACCEPTANCE.json' for name in ['TEACHER_COMPRESSION','PAIRING_CONTROL','GROUPING_CONTROL','EXPERT_COVERAGE','SPACE_ORIENTATION']]]))]
