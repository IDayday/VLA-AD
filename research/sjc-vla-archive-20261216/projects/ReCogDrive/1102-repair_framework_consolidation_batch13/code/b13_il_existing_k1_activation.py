"""Reserve ordinary K1 comparison, with exact feedback reuse and fresh learners."""
from b13_common import *
from b13_il_existing_k1 import BASE,FEEDBACK_BASE
import argparse

DEADLINE=datetime.datetime(2026,11,6,1,tzinfo=datetime.timezone.utc)


def dispatch():
    check_code();code=Path(__file__).parent
    from b13_il_existing_k1_workflow import dispatch as workflow
    workflow()
    task=submit('b13_res_il_existing_k1_report',Path(__file__).resolve(),['report'],cpu=16,
        needs=[need(BASE/'ACCEPTANCE.json','PASS_SUPPLEMENT_IL_K1BEST_NATIVE_FULL_THREE_SEEDS')],priority=259)
    atomic(ROOT/'resources/submissions/reserve_IL_existing_k1_report_v1.json',dict(time=stamp(),tasks=[task],activation=ref(BASE/'ACTIVATED.json')),True)


def report():
    check_code();import numpy as np
    from b13_report import write,table
    from b13_finalize_reports import validate_html
    from b13_il_supplement_report import read_models
    done=read(BASE/'ACCEPTANCE.json');assert done['status']=='PASS_SUPPLEMENT_IL_K1BEST_NATIVE_FULL_THREE_SEEDS'
    selected=read(BASE/'EXPERT_SELECTION.json');assert not selected['uses_TEST']
    core=next(g for g in read(RUN/'workflow/FINAL_ACCEPTANCE.json')['groups'] if g['K']==10 and g['dose']==1.5)
    main=read(RUN/'workflow/MAIN_SELECTION.json');rows=[];oracle_rows=[];gap_rows=[]
    feedback=read(FEEDBACK_BASE/'K1/merged/v1/L0/COMPLETE.json');parent=read(RUN/'full_feedback/v1/K10/merged/v1/L1/COMPLETE.json')
    for pop in ['TRAIN','TUNE','TEST']:
        values=read_models(done['models'],pop).mean(1);reference=main['statistics'][pop]
        rows.append([pop,f'{values.mean():.4f}',f'{values.std(ddof=1):.4f}',f'{reference["mean"]:.4f}',
            f'{values.mean()-reference["Base_ePDMS"]:+.4f}',f'{values.mean()-reference["mean"]:+.4f}'])
        own_oracle=next(r['Oracle_ePDMS'] for r in feedback['rows'] if r['population']==pop)
        core_oracle=next(r['Oracle_ePDMS'] for r in parent['rows'] if r['population']==pop)
        oracle_rows.append([pop,f'{own_oracle:.4f}',f'{core_oracle:.4f}',f'{core_oracle-own_oracle:+.4f}'])
        difference=reference['mean']-values.mean();coverage=core_oracle-own_oracle
        selection=(own_oracle-values.mean())-(core_oracle-reference['mean'])
        assert abs(difference-coverage-selection)<1e-10
        gap_rows.append([pop,f'{difference:+.4f}',f'{coverage:+.4f}',f'{selection:+.4f}'])
    meta=read(NV/'resources/DATA.json');ids=meta['indices']['TEST'];sessions=np.array([meta['rows'][i]['session'] for i in ids])
    names,inverse=np.unique(sessions,return_inverse=True);counts=np.bincount(inverse)
    difference=read_models(done['models'],'TEST').mean(0)-read_models(core['models'],'TEST').mean(0)
    sums=np.bincount(inverse,weights=difference);draws=np.random.default_rng(2026110603).integers(len(names),size=(5000,len(names)))
    interval=np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist()
    models=[[m['seed'],m['epoch'],*[f'{next(r["ePDMS"] for r in m["rows"] if r["main"] and r["population"]==p):.4f}' for p in ['TRAIN','TUNE','TEST']]] for m in done['models']]
    artifact=write('supplement_il_v2_best_single_expert.html','IL／v2：只留下一个最有潜力的现成修法够不够？',[
        ('完整普通结果',table(['范围','单专家均值','seed SD','正式K10','单专家ΔBase','单专家−K10'],rows)
            +f'<p>TEST差值{difference.mean():+.4f}，5000次采集会话配对区间[{interval[0]:+.4f}, {interval[1]:+.4f}]。两边均为单前视、真实完整政策ePDMS、S0信息一次选择并沿用于五噪声。三seed均值不是集成。</p>'),
        ('如何选出这一个专家',f'<p>原正式K10全部是固定centroid_D0。先在完整TUNE上比较十个“Base＋单个既有专家”的场景固定五噪声Oracle，冻结覆盖上限最高的原候选列{selected["column"]}（原slot {selected["original_slot"]}），再重新训练辅助模型和选择器。不用TEST选专家。该比较给单专家保留了选择强者的机会；不代表已搜索所有可能的单专家网络或新方向。</p>'
            +'<p>同一原库的D48、配对、力度1.5、alpha及限幅和掩码全部保持。实际候选/反馈/教师状态是原完整缓存的精确子集；邻接EC边取相应2×2子矩阵，九组全人口随机政策与原十一候选映射政策逐例一致。这里只复用物理行为反馈，不复用旧联合评分或学习权重。</p>'
            +table(['原候选列','TUNE单专家Oracle'],[[r['column'],f'{r["TUNE_subset_Oracle"]:.4f}'] for r in selected['options']])),
        ('从同一起点重训',table(['seed','完整TUNE选轮','TRAIN','TUNE','TEST'],models)
            +'<p>A3来自原IL动作头和零噪声适配，F/H来自原生DrivoR；32768×4轮行为监督、85813×4轮单前视六分项/排序监督与正式方法相同。所有训练初始化清晰，不读历史学习父权重。完成DSW单卡、真实16卡、三seed、完整TUNE选模及实际政策EC复算。TUNE历史已反复使用，TEST也不是全新盲测。</p>'),
        ('差距在库还是在选择',table(['范围','单专家Oracle','正式K10 Oracle','覆盖差'],oracle_rows)
            +table(['范围','K10普通优势','覆盖上限差','两者选择损失之差'],gap_rows)
            +'<p>普通差值＝Oracle差＋选择损失差，属于恒等拆账，不是独立因果解释。更少候选可能更容易选，但不能保证修复覆盖足够；结果按实际数据判断。本项未增加部署计时，不按候选数直接推算端到端提速。</p>'),
        ('执行和复核','<details><summary>条件启动、复用与证据</summary><p>新授权节点获配后，两节点反馈尾部产生串行依赖空档，因此本项提前完成DSW准备并以更低队列优先级提交，所有既有全维任务始终优先，不抢占在途任务。激活发生在北京时间09:00前。原准备的全局均值方向方案未启动，改用更强且可严格复用反馈的现成单专家对照。资产、选择规则、精确子集政策证明、训练及逐例结果位于<code>'+str(BASE)+'</code>。原正式K10主结果不变。</p></details>')],
        finalizing=True,notice='正式IL K10的候选数量补充对照；物理专家不变，辅助与联合选择全部重新训练。')
    atomic(BASE/'REPORT_DELIVERY.json',dict(status='PASS_RESERVE_EXISTING_IL_SINGLE_EXPERT_REPORT',time=stamp(),report=artifact,
        acceptance=ref(BASE/'ACCEPTANCE.json'),selection=ref(BASE/'EXPERT_SELECTION.json'),
        subset_identity=ref(BASE/'SUBSET_IDENTITY_GATE.json'),TEST_delta=float(difference.mean()),TEST_session95CI=interval,
        HTML_validation=validate_html(artifact['path'])),True)
    print('RESERVE_EXISTING_IL_SINGLE_EXPERT_REPORT_PASS',flush=True)


def wait():
    parent=ROOT/'supplement_20261106_e2e/REPORT_DELIVERY.json'
    print('RESERVE_EXISTING_IL_SINGLE_EXPERT_WAITING_PLANNED_GPU_WORK',flush=True)
    while not parent.exists():
        if datetime.datetime.now(datetime.timezone.utc)>=DEADLINE:
            atomic(BASE/'ACTIVATION_DECISION.json',dict(status='RESERVE_NOT_ACTIVATED_BEFORE_MINIMUM_WORK_DEADLINE',time=stamp(),
                no_formal_neural_training_submitted=True),True);print('RESERVE_EXISTING_IL_SINGLE_EXPERT_NOT_ACTIVATED',flush=True);return
        time.sleep(60)
    assert read(parent)['status']=='PASS_SUPPLEMENT_IL_V2_COMBINED_REPORT'
    if datetime.datetime.now(datetime.timezone.utc)>=DEADLINE:
        atomic(BASE/'ACTIVATION_DECISION.json',dict(status='RESERVE_NOT_ACTIVATED_BEFORE_MINIMUM_WORK_DEADLINE',time=stamp(),no_formal_neural_training_submitted=True),True);return
    assert __import__('socket').gethostname().startswith('dsw-')
    from b13_il_existing_k1 import prepare as subset
    from b13_il_existing_k1_workflow import prepare,A_smoke
    if not (BASE/'PREPARATION.json').exists():subset()
    prepare()
    import torch
    assert torch.cuda.device_count()==1
    while torch.cuda.mem_get_info()[0]<80*(1<<30):time.sleep(30)
    A_smoke()
    atomic(BASE/'ACTIVATED.json',dict(status='ACTIVATED_RESERVE_EXISTING_IL_SINGLE_EXPERT_AFTER_PLANNED_GPU_WORK',time=stamp(),
        original_planned_report=ref(parent),deadline=DEADLINE.isoformat(),DSW=ref(BASE/'A_DSW_GATE.json'),
        identity_subset=ref(BASE/'SUBSET_IDENTITY_GATE.json')),True)
    dispatch();print('RESERVE_EXISTING_IL_SINGLE_EXPERT_FRESH_TRAINING_SUBMITTED',flush=True)


def start():
    """Prepare now; the unchanged resident gives all original work precedence."""
    check_code()
    assert datetime.datetime.now(datetime.timezone.utc)<DEADLINE
    assert not (BASE/'ACTIVATED.json').exists()
    effective=read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')
    assert len(effective['allowed_pods'])==2
    assert (BASE/'SUBSET_IDENTITY_GATE.json').exists()
    assert __import__('socket').gethostname().startswith('dsw-')
    from b13_il_existing_k1_workflow import prepare,A_smoke
    prepare()
    import torch
    assert torch.cuda.device_count()==1
    while torch.cuda.mem_get_info()[0]<80*(1<<30):time.sleep(30)
    A_smoke()
    atomic(BASE/'ACTIVATED.json',dict(status='ACTIVATED_RESERVE_EXISTING_IL_SINGLE_EXPERT_IN_DEPENDENCY_GAP',
        time=stamp(),deadline=DEADLINE.isoformat(),DSW=ref(BASE/'A_DSW_GATE.json'),
        identity_subset=ref(BASE/'SUBSET_IDENTITY_GATE.json'),
        reason='Two admitted nodes leave a feedback tail dependency gap; all original tasks have strictly higher priority.',
        priorities=dict(original_at_most=160,reserve_at_least=259),
        no_inflight_preemption=True,no_global_scheduler_change=True),True)
    dispatch()
    print('RESERVE_EXISTING_IL_SINGLE_EXPERT_LOW_PRIORITY_GAP_WORK_SUBMITTED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['wait','start','dispatch','report']);a=p.parse_args();globals()[a.action]()
