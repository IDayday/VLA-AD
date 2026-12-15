"""Render the accepted random-direction comparison, without changing older sections."""
import html
import numpy as np


def render(data, root, table):
    def f(v): return f'{v:.4f}'
    def signed(v): return f'{v:+.4f}'
    models=data['models']; baseline=data['main_population_metrics']; pops=['TRAIN','TUNE','TEST']
    text='<section id="learned-space-random-directions"><h2>有效D48已经给定，专家方向还需要从修复经验中提炼吗？</h2>'
    text+='<p>原GT配对发现的D48完全不变，只把32个固定中心方向换成空间内独立高斯随机方向。逐候选匹配物理RMS、α2／限幅、λ1、编辑掩码和Base零量；三库各用自己的原动作头真实反馈，从相同初始化重新训练三步行为预览A和选择器F。它保留了GT学得的空间，不能称为完全无GT随机干预。</p>'
    rows=[]
    for pop in pops:
        m=baseline[pop]
        rows.append(['正式学得方向',pop,f(m['ePDMS']),f(m['Oracle_ePDMS']),signed(m['delta_Base']),'0.0000',f(m['Oracle_ePDMS']-m['ePDMS'])])
        for bank in models:
            q=bank['metrics'][pop]; oracle=q['Oracle']['Oracle_ePDMS']
            rows.append([str(bank['construction_seed']),pop,f(q['ePDMS']),f(oracle),signed(q['delta_Base']),signed(q['delta_main']),f(oracle-q['ePDMS'])])
    text+=table(['构库方式／seed','范围','普通ePDMS','本库Oracle','普通−IL Base','普通−正式方法','Oracle−普通'],rows)
    summary=[]
    for pop in pops:
        ordinary=np.array([m['metrics'][pop]['ePDMS'] for m in models])
        oracle=np.array([m['metrics'][pop]['Oracle']['Oracle_ePDMS'] for m in models])
        summary.append([pop,f(ordinary.mean()),f(ordinary.std(ddof=1)),f(oracle.mean()),f(oracle.std(ddof=1))])
    text+=table(['三库汇总范围','普通均值','普通样本SD','Oracle均值','Oracle样本SD'],summary)
    worst=next(m for m in models if m['construction_seed']==data['worst_display_seed'])
    text+='<p>按预先声明的最低TEST摘要规则，对应构库seed为 <b>'+str(worst['construction_seed'])+'</b>，TEST '+f(worst['metrics']['TEST']['ePDMS'])+'。该库全部集合、Oracle和成本沿用同一身份，不逐项挑最差。三组训练seed均为20261027，以上SD描述构库随机性，不能称为三训练seed稳定性。最低随机观察与正式方法历史最高TEST观察的比较存在极值选择偏差。</p>'
    text+='<details><summary>选择变化、会话区间与原Base群体</summary>'
    text+=table(['构库seed','F验证选择轮','TEST非Base选择','TEST−正式方法会话95%区间'],[[str(m['construction_seed']),str(m['selected_F_epoch']),str(m['metrics']['TEST']['nonBase'])+'/12146',str([round(v,4) for v in m['paired_session_TEST_95pct_vs_main']])] for m in models])
    rows=[]
    for bank in models:
        for g in bank['groups']:
            if g['population']=='TEST':
                rows.append([str(bank['construction_seed']),html.escape(g['group']),str(g['scenes']),signed(g['delta']) if g['delta'] is not None else '—',signed(g['contribution']),str(g['improved']),str(g['harmed'])])
    text+=table(['构库seed','原Base组','场景数','组内增益','整体贡献','改善数','受损数'],rows)
    text+='<p>群体按同一IL Base五噪声均分固定为低于70、70至90（含90）、高于90。所有候选联合评分；S0决定一个场景固定候选，沿用于S0—S4，最终重新执行原G五步。普通评价重算实际混合策略的相邻EC；Oracle使用同一场景固定选择及已验收的链式求解，不以逐噪声赢家或固定Base邻居的条件分数替代。单训练seed的会话区间不能代表训练随机性。</p></details>'
    text+='<details><summary>库里是否有好候选，是否只有一种修法？</summary>'
    coverage=[]
    for label,entries in [('正式学得方向',data['main_conditional_coverage'])]+[(str(m['construction_seed']),m['conditional_coverage']) for m in models]:
        c=entries['TEST'];coverage.append([label,f(c['own_label_mean_positive_experts']),str(c['own_label_no_positive_expert']),str(c['own_label_all_candidates_below_70']),f(c['own_label_high_quality_within_one_count_mean']),str(c['own_label_at_least_two_high_quality_near_best']),f(c['training_label_mean_selected_regret'])])
    text+=table(['TEST库','平均正收益专家数','无正收益专家场景','候选全低于70场景','平均高质量近优候选数','至少两个高质量近优场景','训练标签平均错选差距'],coverage)
    text+='<p>本表仅是候选覆盖诊断：质量与正收益按五噪声均分、固定Base邻居的条件分数计算；高质量近优指达到90且距该场景最好条件分数不超过1。最后一列按训练用单替换边际标签比较所选与最好候选，包含入／出边影响。它们不能替代上表实际混合策略ePDMS或链式Oracle，也不能把所有候选都很差时的并列当作多个好答案。三集合完整统计及高代价错排索引保存在机器记录。</p></details>'
    text+='<details><summary>三步预览是否准确表达了候选原本会怎样开？</summary>'
    fidelity=[]
    for label,entries in [('正式学得方向',data['main_behavior_fidelity'])]+[(str(m['construction_seed']),m['behavior_fidelity']) for m in models]:
        for pop in pops:
            v=entries[pop];fidelity.append([label,pop,f(v['all_candidates_ADE_m']),f(v['all_candidates_FDE_m']),f(v['intervention_xy_change_error_m']),f(v['chosen_branch_ADE_m'])])
    text+=table(['构库方式／seed','范围','全候选平均位移误差m','全候选终点误差m','干预相对Base的变化误差m','所选候选位移误差m'],fidelity)
    text+='<p>用同一次S0比较A三步物理轨迹摘要与独立原G五步的真实物理轨迹；位移误差按8个轨迹点的欧氏距离平均，终点误差只看末点。变化误差比较“候选−Base”的预测变化与真实变化，只在32个非Base候选上平均。它们是行为拟合诊断，不是ePDMS；误差更大本身不能证明它解释了多少选择损失。圆周航向误差、Base分支误差与来源也保存在机器记录。</p></details>'
    text+='<details><summary>训练课程、完整验证与每套模型成本</summary>'
    rows=[]
    for m in models:
        for stage in m['training_costs']:
            rows.append([str(m['construction_seed']),stage['part'],f(stage['queue_wall_seconds']/3600),f(stage['allocated_GPU_hours']),f(stage['rank_CPU_seconds']/3600),f(stage['peak_single_GPU_allocated_GiB']),str(stage['trainable_parameters']),str(stage['updates_full_course'])])
    text+=table(['构库seed','模块','完整任务墙钟h','分配GPU-h','rank CPU-h','单卡峰值GiB','可更新参数','完整更新数'],rows)
    rows=[]
    for m in models:
        for stage in m['stage_costs']:
            rows.append([str(m['construction_seed']),stage['stage'],f(stage['summed_task_wall_seconds']/3600),f(stage['allocated_GPU_hours']),f(stage['reserved_CPU_hours'])])
    text+=table(['构库seed','阶段','各任务墙钟之和h','分配GPU-h','CPU预留h'],rows)
    text+='<p>A采用DIRECT3：32,768个相同真实TRAIN教师场景，四轮4,096更新、131,072场景曝光，固定取E4。F用85,813例自然TRAIN，四轮5,364更新、343,252有效场景曝光；E0至E4均完成17,475例TUNE，只按完整TUNE选择、平局取早。选中F前缀的更新数为所选epoch×1,341，曝光为epoch×85,813；即使E0当选，完整选模课程仍非零成本。</p>'
    text+='<p>训练表为本套实际任务的全课程成本，F任务包括内联验证和最终评价，不能当成仅反向传播耗时。阶段表的墙钟是任务之和；不同节点可重叠，不能当整套关键路径。rank CPU-h是训练进程实耗，CPU预留h是调度预算，两者不同；未单独记录的反馈子进程CPU实耗记为未知，不伪造为零。填充不计科研成本。冻结VLM、DINO与最终G不计入表中A/F模块参数量；原配对、原空间、公开预训练与未变输入缓存注明复用，不表示原始成本为零。</p>'
    curves=[]
    for m in models:
        for c in m['full_TUNE_curve']:
            curves.append([str(m['construction_seed']),str(c['epoch']),f(c['ePDMS']),'是' if c['epoch']==m['selected_F_epoch'] else ''])
    text+=table(['构库seed','F epoch','完整TUNE ePDMS','本库选中'],curves)
    text+='<p>本项没有新增原图部署计时、navhard或HUGSIM；不能把结构相同解释为已经测得相同的实际性能。</p></details>'
    text+='<details><summary>随机生成、复现与验收依据</summary><p>三库预声明构库seed＝2026111601／02／03，生成器为NumPy PCG64标准高斯32×48，仅读取原正交基、对应槽位标量幅度和seed。方向在读取本库真实反馈前冻结，不改符号、不按评分筛选、不排斥靠近原方向、不混合三库。每套32方向对所有场景固定。有效空间由GT保留，本对照与全384随机偏置、随机48维子空间各回答不同问题。</p><p>DSW单卡与真实16卡均做本库自己的轨迹、原生教师状态、梯度、覆盖和权重一致性检查；完整三集合真实策略重新独立聚合。各模型来源、频次、逐噪声分数、Oracle、TUNE曲线及成本见 <code>'+html.escape(str(root/'analysis/FULL_RESULTS_AND_COSTS_V2.json'))+'</code>；最终验收见 <code>'+html.escape(str(root/'acceptance/FULL_WORKFLOW_COMPLETE_V2.json'))+'</code>。完整保留三库，不将最差观察当随机均值，也不预设随机必须失败。</p></details></section>'
    return text
