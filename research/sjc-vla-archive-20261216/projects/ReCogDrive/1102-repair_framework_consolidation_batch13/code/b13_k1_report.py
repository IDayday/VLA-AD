"""Report native RL K1 controls without assuming that multiple experts must win."""
from b13_common import *
from b13_k1_fit import BASE
from b13_report import write,table,e
from b13_finalize_reports import f,signed,detail,bounds,validate_html
from b13_k1_diagnostics import analyze
import argparse


def statistics(done):
    import numpy as np
    meta=read(BASE/'CASES.json');ids=np.array(meta['indices']['TEST']);sessions=np.array([meta['cases'][int(i)]['session'] for i in ids])
    names,which=np.unique(sessions,return_inverse=True);counts=np.bincount(which)
    draws=np.random.default_rng(2026110503).integers(len(names),size=(4000,len(names)))
    def interval(value):
        sums=np.bincount(which,weights=value,minlength=len(names));return np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist()
    core=read(ROOT/'stage2_strength/ACCEPTANCE.json');actual=[]
    for row in core['results']:
        if row['dose']!='L15' or row['population']!='TEST':continue
        p=read(row['source']['path']);z=np.load(p['result']['path']);assert np.array_equal(z['indices'],ids);actual.append(z['selected_per_noise'].mean(1))
    assert len(actual)==3;reference=np.stack(actual).mean(0);assert abs(reference.mean()-92.40739184664649)<1e-9
    rows=[]
    for group in done['groups']:
        values=[]
        for model in group['models']:
            row=next(r for r in model['rows'] if r['main'] and r['population']=='TEST');p=read(row['source']['path']);z=np.load(p['result']['path'])
            assert np.array_equal(z['indices'],ids);values.append(z['selected_per_noise'].mean(1))
        value=np.stack(values).mean(0);rows.append(dict(family=group['family'],dose=group['dose'],delta_formal_K8=float((value-reference).mean()),session95CI=interval(value-reference)))
    p=ROOT/'stage2_strength/L15/merged/COMPLETE.json';d=read(p);truth=np.load(d['components']['path'],mmap_mode='r')
    core_oracle={pop:float(np.asarray(truth[meta['indices'][pop],...,0]).mean(2).max(1).mean()*100) for pop in ['TRAIN','TUNE','TEST']}
    return dict(status='PASS_B13_K1_NATIVE_PAIRED_STATISTICS',time=stamp(),rows=rows,core_Oracle=core_oracle,sessions=len(names),resamples=4000,
        intervals_conditional_on_trained_policies=True,no_multiple_comparison_correction=True)


def render(a):
    check_code();done=read(BASE/'ACCEPTANCE.json');assert done['status']=='PASS_B13_K1_NATIVE_RL_COMPLETE_COMPARISON'
    erratum=read(BASE/'summary_correction_v1/ACCEPTANCE.json')
    assert erratum['status']=='PASS_B13_K1_LIBRARY_SUMMARY_CORRECTION_ONLY' and len(erratum['records'])==15
    assert all(ref(r['original']['path'])==r['original'] for r in erratum['records'])
    if (BASE/'STATISTICS.json').exists():stats=read(BASE/'STATISTICS.json')
    else:
        stats=statistics(done);atomic(BASE/'STATISTICS.json',stats,True)
    diagnostics=analyze(done)
    rows=[];individual=[];oracle=[];first=[]
    for model in sorted([m for m in done['models'] if m['seed']==20261026],key=lambda m:(m['family'],m['dose'])):
        rr={r['population']:r for r in model['rows'] if r['main']}
        first.append([model['family'],model['dose'],model['epoch'],*[f(rr[p]['PDMS']) for p in ['TRAIN','TUNE','TEST']]])
        for pop in ['TRAIN','TUNE','TEST']:oracle.append([model['family'],model['dose'],pop,f(rr[pop]['Oracle_PDMS']),f(stats['core_Oracle'][pop])])
    for group in done['groups']:
        test=group['statistics']['TEST'];rows.append([group['family'],group['dose'],*[f(group['statistics'][p]['mean']) for p in ['TRAIN','TUNE','TEST']],
            f(test['training_seed_SD']),signed(test['delta']),f(test['Oracle_PDMS'])])
        for model in group['models']:
            rr={r['population']:r for r in model['rows'] if r['main']}
            individual.append([model['family'],model['dose'],model['seed'],model['epoch'],*[f(rr[p]['PDMS']) for p in ['TRAIN','TUNE','TEST']]])
    test=done['main_statistics']['TEST'];core=done['formal_K8']['TEST']['PDMS_mean'];diff=test['mean']-core
    best_group=max(done['groups'],key=lambda g:g['statistics']['TEST']['mean'])
    best_group_difference=best_group['statistics']['TEST']['mean']-core
    # Check every declared family before making a statement about K1 overall.
    # The TUNE-selected main result cannot erase a competitive alternative.
    if best_group_difference>.05:
        conclusion='至少一种已测试单专家的三种子TEST均值超过正式多专家，不能把本次实验写成“单专家必然不够”；验证选出的主配置与这项TEST观察分别报告。'
    elif best_group_difference>=-.05:
        conclusion='至少一种已测试单专家与正式多专家的普通分数接近，当前证据不能支持所有K1都明显不够。'
    elif all(r['session95CI'][1]<0 for r in stats['rows']):
        conclusion='本次五种单专家方案的普通分数均低于正式多专家，相应会话配对区间也位于零以下。这支持保留当前多专家设计，但结论仅限本次输入、算子族和预算；仍需结合Oracle区分修复覆盖与选择困难。'
    else:
        conclusion='本次五种单专家的普通分数点值均较低，但部分会话配对区间跨零，尚不能把全部差距认定为稳定优势；应结合Oracle和拟合曲线解释。'
    matrix=read(BASE/'CAL_SELECTION.json');capacity=read(BASE/'engineering/MATH_GATE.json')['MLP_parameters']
    parameter_reference=read(BASE/'engineering/CORE_OPERATOR_PARAMETER_REFERENCE.json')
    highest=max(done['models'],key=lambda m:next(r['PDMS'] for r in m['rows'] if r['main'] and r['population']=='TEST'))
    highest_score=next(r['PDMS'] for r in highest['rows'] if r['main'] and r['population']=='TEST')
    decomposition=table(['K1算子','λ','K8−K1普通分','库覆盖差','选择损失差'],[
        [r['family'],r['dose'],signed(r['decomposition']['K8_minus_K1']),signed(r['decomposition']['Oracle_coverage_difference']),
         signed(r['decomposition']['selection_regret_difference'])] for r in diagnostics['groups'] if r['population']=='TEST'])
    bands=table(['K1算子','Base分数组','场景数','组内ΔBase','对总分贡献','修复选择率','受损比例','受损时均值变化'],[
        [r['family'],b['group'],b['scenes'],signed(b['mean_delta']),signed(b['overall_contribution']),
         f(b['expert_selection_fraction']),f(b['harm_fraction']),signed(b['mean_harm_when_harmed'])]
        for r in diagnostics['groups'] if r['population']=='TEST' for b in r['bands']])
    coverage=table(['K1算子','λ','强制修复分','强制ΔBase','有收益场景','仅K1有收益','仅K8有收益','五噪声全获益比例'],[
        [r['family'],r['dose'],f(r['forced_PDMS']),signed(r['forced_delta']),r['positive_scenes'],
         r['only_K1_positive'],r['only_K8_positive'],f(r['all_five_noise_positive_fraction'])]
        for r in diagnostics['variants'] if r['population']=='TEST'])
    fit=table(['拟合侧','MLP宽度','初始化','更新步数','参数量','训练MSE','留出MSE'],[
        [r['stage'],r['width'],r['seed'],r['updates'],r['parameters'],f(r['training_normalized_MSE']),
         '—' if r['held_pair_normalized_MSE'] is None else f(r['held_pair_normalized_MSE'])]
        for r in diagnostics['MLP_fit_checkpoints']])
    sources=[BASE/'PLAN.md',BASE/'SOURCE_ACCEPTANCE.json',BASE/'CAL_SELECTION.json',BASE/'LIBRARIES_READY.json',BASE/'ACCEPTANCE.json',BASE/'STATISTICS.json',BASE/'DIAGNOSTICS.json',BASE/'engineering/CORE_OPERATOR_PARAMETER_REFERENCE.json',BASE/'CANONICAL_SUMMARIES.json',BASE/'summary_correction_v1/ACCEPTANCE.json',ROOT/'stage2_strength/ACCEPTANCE.json']
    sections=[
        ('结论与比较基准',f'<p>本报告比较“Base＋一个共享修复算子”和正式RL／v1.1原生D48／K8／λ1.5工作流。完整验证选择的K1为<b>{e(done["main_family"])}／λ{done["main_dose"]}</b>，TEST三训练种子均值<b>{test["mean"]:.4f}</b>，对Base{test["delta"]:+.4f}，对正式K8的92.4074变化<b>{diff:+.4f}</b>。</p><p>'+conclusion+'</p>'
            +f'<p>25个验证选轮次模型中的最高TEST观察为<b>{highest_score:.4f}</b>，来自{e(highest["family"])}／λ{highest["dose"]}／{highest["seed"]}／E{highest["epoch"]}。它是TEST排序的单模型观察，与验证选择的三种子主比较分列。</p>'),
        ('为什么这是一组较强的K1对照','<p>复用正式核心的同一批配对和原生D48：1452对INNER拟合、2021例跨会话CAL的S0—S2及原自然权重选参数、1807对ALLTRAIN重拟合。完整Token RMS、D0、编辑掩码、alpha2及cap2D0均沿用原定义，不使用旧E1五折配方，也不混入IL端点。</p>'
            +table(['单专家算子','作用'],[['均值平移','全局共享配对增量'],['中心方向','避免均值幅度相消被误当作方向不适用'],['高斯OT','全局仿射、坐标耦合和协方差变换'],['MLP256','两个256维隐藏层，条件非线性修复'],['MLP512','两个512维隐藏层，更大容量对照']])
            +table(['MLP宽度','单网络参数量','正式K8的两个MLP总参数','假设八个均为MLP的参数上限'],[
                [w,n,parameter_reference['actual_core_MLP_parameters'],parameter_reference['hypothetical_eight_MLP_upper_bound']] for w,n in capacity.items()])
            +'<p>正式八专家是六个固定中心方向和两个MLP，并非八个MLP。这里只比较修复映射参数，不计两边共有的子空间、辅助行为模型和评分模块。两种大MLP均用两个声明初始化，保存2000／8000／16000更新；原CAL真实行为选端点与初始化，再按该配方全部重拟合。最大更新量对应假设八个原型MLP各2000步的总曝光，已高于正式库实际保留的两个MLP预算。更大的容量和训练预算是刻意给K1的机会，因此不是只改变K的一项纯变量实验。</p>'),
        ('完整普通模型结果',table(['算子','验证选λ','TRAIN均值','TUNE均值','TEST均值','TEST seed SD','TEST ΔBase','TEST Oracle'],rows)
            +detail('15个首种子配置，包括未进入复验的力度',table(['算子','λ','TUNE主轮','TRAIN','TUNE','TEST'],first))
            +detail('三训练种子逐模型结果',table(['算子','λ','种子','主轮','TRAIN','TUNE','TEST'],individual))
            +'<p>每种算子先按完整TUNE选择力度，再补两个训练种子；跨算子也按三种子完整TUNE确定主要配置。每个二候选库使用自己的实际反馈，从声明初始化重训三步辅助及单前视联合评价；没有套用旧九候选选择器。</p>'+bounds()),
        ('库里没有答案，还是没有选中',detail('全部力度、完整人口Oracle',table(['K1算子','λ','范围','K1 Oracle','正式K8 Oracle'],oracle))
            +'<p>若K1 Oracle本身较低，支持单一算子对修复需求覆盖不足；若Oracle相近而普通成绩较低，优先指向行为预测与接受判断。大MLP能随输入变化，可能在一个网络里表达多种修法，不能把“一个网络”和“只有一种固定方向”混为一谈。</p>'
            +table(['K1算子','λ','TEST相对正式K8','会话配对95%区间'],[[r['family'],r['dose'],signed(r['delta_formal_K8']),str([round(v,4) for v in r['session95CI']])] for r in stats['rows']])
            +f'<p>按{stats["sessions"]}个会话整组重采样{stats["resamples"]}次，区间以已训练政策为条件，未做多重比较校正。Oracle只作事后上限；它也不能保证普通模型兑现收益。</p>'
            +decomposition+'<p>普通分差＝两库的Oracle差＋两边选择损失的差。这是同一批真实分数的恒等拆账，帮助定位差距，不是两个相互独立的因果实验。数值为正表示该项让正式K8领先，负值表示该项有利于K1。</p>'
            +detail('强制修复与互补覆盖：TEST全部15套单专家配置',coverage)
            +detail('失败、中间与高分组：普通选择贡献和损伤',bands)
            +'<p>分组按Base的五噪声均分定义；比例对三个独立训练模型取平均，不是把三模型集成为一次部署。没有按场景从不同K1算子中挑选。</p>'),
        ('参数冻结、复用与解释范围',detail('原CAL的参数选择',table(['候选','CAL增益','CAL是否用于拟合'],[[r['operator'],f(r['weighted_K1_Oracle_gain']),'否'] for r in matrix['rows']]))
            +detail('大MLP的拟合端点与留出误差',fit)
            +detail('高斯OT数值检查',table(['拟合侧','收缩强度','失败协方差条件数','协方差映射相对残差'],[
                [r['stage'],r['shrinkage'],f(r['failure_condition']),f'{r["covariance_mapping_relative_error"]:.3e}'] for r in diagnostics['OT_numerics']]))
            +'<p>不同K1算子／力度的反馈可以合批采集，但每套正式模型只看Base和一个专家，分别重算二候选联合评分。不能按场景从多个算子里挑最好，再把那个多算子上限称作K1。</p><p>本实验只支持对已测试空间、输入、算子族和预算的判断，不证明任何可能的单专家结构都不够。正常样本损伤按真实总分计入，不另加安全事件否决条件。</p>'
            +detail('摘要索引纠错与数值来源','<p>早期库描述JSON的rows字段因混合数组索引把候选轴移到场景轴，导致内部Oracle摘要错误。原描述文件、原始逐场景轨迹、评分、delta和教师状态全部保留；正确摘要另存summary_correction_v1，并由CANONICAL_SUMMARIES.json指向。训练只读取教师状态和delta，评分与本报告从逐候选五噪声数组重算，未使用错误摘要，也没有因此更改候选、权重、选模或评价协议。</p>')
            +detail('证据与SHA256',table(['证据','SHA256'],[[str(p),sha(p)] for p in sources])))]
    artifact=write('stage10_single_expert_control.html','单一修复专家是否足够：对齐正式RL核心的K1对照',sections,finalizing=True,
        notice='原生RL／v1.1 K1完整工作流、三力度与必要重复已验收；普通成绩和Oracle分别报告，结论不预设专家越多越好。')
    validation=validate_html(artifact['path'])
    atomic(BASE/'REPORT_DELIVERY.json',dict(status='PASS_B13_K1_NATIVE_COMPLETE_REPORT_DELIVERY',time=stamp(),report=artifact,
        source=ref(BASE/'ACCEPTANCE.json'),statistics=ref(BASE/'STATISTICS.json'),diagnostics=ref(BASE/'DIAGNOSTICS.json'),
        summary_correction=ref(BASE/'summary_correction_v1/ACCEPTANCE.json'),HTML_validation=validation,prior_reports_unchanged=True),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.parse_args();render(None)
