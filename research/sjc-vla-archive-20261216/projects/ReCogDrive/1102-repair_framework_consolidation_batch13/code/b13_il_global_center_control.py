"""Conditional reserve activation only after planned GPU work, before 09:00 BJ."""
from b13_common import *
from b13_il_k1_reserve import BASE,FEEDBACK_BASE,CONTROL_LIBRARY
import argparse

DEADLINE=datetime.datetime(2026,11,6,1,tzinfo=datetime.timezone.utc)


def gate():
    import numpy as np
    manifest=read(FEEDBACK_BASE/'CASES.json');count=0
    for index in manifest['teacher32'][:64]:
        c=manifest['cases'][index];receipt=read(FEEDBACK_BASE/'K1/real16/cases'/c['token']/'COMPLETE.json')
        assert receipt['K']==1 and receipt['doses']==[1.5] and receipt['library']==ref(CONTROL_LIBRARY)
        with np.load(receipt['arrays']['path']) as z:
            assert z['delta'].shape==(1,2,384) and z['terms'].shape==(1,2,5,3) and z['teacher_final'].shape==(1,2,8,3)
            assert z['states'].dtype==np.float64 and np.isfinite(z['terms']).all();count+=1
    atomic(FEEDBACK_BASE/'REAL16_GATE.json',dict(status='PASS_RESERVE_IL_SINGLE_CENTER_REAL16',time=stamp(),scenes=count,
        only_candidate_count_and_centroid_fitting_group_changed=True),True)


def dispatch():
    check_code();code=Path(__file__).parent;worker=code/'b13_il_k1_feedback.py';merge=code/'b13_il_k1_merge.py';tasks=[]
    assert read(FEEDBACK_BASE/'DSW_GATE.json')['K']==1
    ready=need(BASE/'ACTIVATED.json','ACTIVATED_RESERVE_IL_SINGLE_CENTER_AFTER_PLANNED_GPU_WORK')
    tasks.append(submit('b13_r165_globalcenter_real16',worker,['pool','--K',1,'--scope','real16','--world',64,'--fast'],gpu=16,cpu=144,needs=[ready],priority=610))
    tasks.append(submit('b13_r165_globalcenter_real16_gate',Path(__file__).resolve(),['gate'],cpu=24,
        needs=[need(FEEDBACK_BASE/'K1/real16/pools/00/COMPLETE.json','COMPLETE_B13_IL_FULL_FEEDBACK_POOL')],priority=600))
    tasks.append(submit('b13_r165_globalcenter_mixed_gate',merge,['mixed_gate','--K',1],cpu=24,
        needs=[need(FEEDBACK_BASE/'REAL16_GATE.json','PASS_RESERVE_IL_SINGLE_CENTER_REAL16')],priority=600))
    for pool in range(4):
        tasks.append(submit('b13_r165_globalcenter_pool'+str(pool),worker,['pool','--K',1,'--scope','formal','--world',256,'--pool',pool,'--fast'],
            gpu=16,cpu=144,needs=[need(FEEDBACK_BASE/'MIXED_POLICY_GATE.json','PASS_B13_IL_NEW_CANDIDATES_OFFICIAL_MIXED_POLICY')],priority=610))
    tasks.append(submit('b13_r165_globalcenter_merge',merge,['merge','--K',1],cpu=48,
        needs=[need(FEEDBACK_BASE/f'K1/formal/pools/{pool:02d}/COMPLETE.json','COMPLETE_B13_IL_FULL_FEEDBACK_POOL') for pool in range(4)],priority=600))
    tasks.append(submit('b13_r165_globalcenter_cross_policy_gate',code/'b13_il_cross_policy_review.py',['--single-center'],cpu=16,
        needs=[need(FEEDBACK_BASE/'K1/merged/v1/L0/COMPLETE.json','COMPLETE_B13_IL_FULL_POLICY_LIBRARY')],priority=600))
    from b13_il_k1_workflow import dispatch as workflows
    workflows()
    tasks.append(submit('b13_r165_globalcenter_report',Path(__file__).resolve(),['report'],cpu=16,
        needs=[need(BASE/'ACCEPTANCE.json','PASS_SUPPLEMENT_IL_K1CENTER_NATIVE_FULL_THREE_SEEDS'),
               need(BASE/'CROSS_POLICY_INDEPENDENT_GATE.json','PASS_SUPPLEMENT_IL_SINGLE_CENTER_BOTH_NONBASE_POLICY_EDGES')],priority=600))
    atomic(ROOT/'resources/submissions/r165_global_center_feedback_v2.json',dict(time=stamp(),tasks=tasks,
        conditional_reserve_activated=True,source_activation=ref(BASE/'ACTIVATED.json')),True)


def report():
    check_code();import numpy as np
    from b13_report import write,table
    from b13_finalize_reports import validate_html
    from b13_il_supplement_report import read_models
    own=read(BASE/'ACCEPTANCE.json');assert own['status']=='PASS_SUPPLEMENT_IL_K1CENTER_NATIVE_FULL_THREE_SEEDS'
    core=next(g for g in read(RUN/'workflow/FINAL_ACCEPTANCE.json')['groups'] if g['K']==10 and g['dose']==1.5)
    main=read(RUN/'workflow/MAIN_SELECTION.json');rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        values=read_models(own['models'],pop).mean(1);reference=main['statistics'][pop]
        rows.append([pop,f'{values.mean():.4f}',f'{values.std(ddof=1):.4f}',f'{reference["mean"]:.4f}',
            f'{values.mean()-reference["Base_ePDMS"]:+.4f}',f'{values.mean()-reference["mean"]:+.4f}'])
    meta=read(NV/'resources/DATA.json');ids=meta['indices']['TEST'];sessions=np.array([meta['rows'][i]['session'] for i in ids])
    names,inverse=np.unique(sessions,return_inverse=True);counts=np.bincount(inverse)
    delta=read_models(own['models'],'TEST').mean(0)-read_models(core['models'],'TEST').mean(0)
    sums=np.bincount(inverse,weights=delta);draws=np.random.default_rng(2026110603).integers(len(names),size=(5000,len(names)))
    interval=np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist()
    oracle_rows=[]
    for label,path in [('单中心',FEEDBACK_BASE/'K1/merged/v1/L0/COMPLETE.json'),('正式K10',RUN/'full_feedback/v1/K10/merged/v1/L1/COMPLETE.json')]:
        for r in read(path)['rows']:oracle_rows.append([label,r['population'],f'{r["Oracle_ePDMS"]:.4f}',f'{r["delta"]:+.4f}'])
    models=[[m['seed'],m['epoch'],*[f'{next(r["ePDMS"] for r in m["rows"] if r["main"] and r["population"]==p):.4f}' for p in ['TRAIN','TUNE','TEST']]] for m in own['models']]
    artifact=write('supplement_il_v2_single_center.html','IL／v2的单中心修法与正式十专家：匹配端到端对照',[
        ('完整普通结果',table(['范围','K1均值','K1 seed SD','正式K10','K1 ΔBase','K1−K10'],rows)
            +f'<p>TEST差值{delta.mean():+.4f}，5000次会话整组配对区间[{interval[0]:+.4f}, {interval[1]:+.4f}]。普通策略均用S0信息固定一个场景的选择并沿用于五噪声；真实整组政策ePDMS含相邻EC，不是Oracle。</p>'),
        ('只合并修复模式，保持哪些条件','<p>正式IL K10全部是固定centroid_D0。本对照使用同2386真实配对、同D48、同每对投影差分单位化再平均的公式，把十个组改成一个全局组。D0、alpha2、cap2D0、力度1.5、编辑掩码不变；不引入MLP、GT新优化或新力度搜索。因此比较单个固定中心和多个固定中心，不能据此否定任意条件化单专家。</p><p>每组从相同原IL动作头、零噪声适配与原生DrivoR起点，重训四轮三步辅助和四轮单前视六分项/排序评分，32768/85813曝光及完整TUNE选轮不变。三seed独立训练，不套旧选择器；TEST历史已反复使用，不称新盲测。</p>'),
        ('候选覆盖与重复',table(['库','范围','Oracle ePDMS','Oracle ΔBase'],oracle_rows)+table(['seed','TUNE选轮','TRAIN','TUNE','TEST'],models)
            +'<p>Oracle按相同场景固定五噪声及政策EC求解口径独立重算。候选数少不等于端到端延迟同比降低；本对照未增加部署计时。</p>'),
        ('依赖与证据','<details><summary>条件启动、真实反馈和验收</summary><p>原定K1、IL全维与轻量补充、单个现成专家及两条原生评分迁移报告均验收后，仍早于北京时间09:00，才以更低优先级激活本组。它与只保留一个现成专家不同，重新汇集全部2386配对拟合全局中心。配置、DSW/真实16卡、反馈、三seed预测及逐例实际政策分数保存在<code>'+str(BASE)+'</code>。原IL K10正式主结果保持不变。</p></details>')],
        finalizing=True,notice='条件启动的完整普通端到端补充；只检验固定中心算子族内的单一与多种修法。')
    atomic(BASE/'REPORT_DELIVERY.json',dict(status='PASS_RESERVE_IL_SINGLE_CENTER_REPORT',time=stamp(),report=artifact,
        acceptance=ref(BASE/'ACCEPTANCE.json'),TEST_delta=float(delta.mean()),TEST_session95CI=interval,
        HTML_validation=validate_html(artifact['path'])),True)
    print('RESERVE_IL_SINGLE_CENTER_REPORT_COMPLETE',flush=True)


def wait():
    receipt=ROOT/'supplement_20261106_e2e/REPORT_DELIVERY.json'
    print('RESERVE_IL_SINGLE_CENTER_WAITING_PLANNED_GPU_COMPLETION',flush=True)
    while not receipt.exists():
        if datetime.datetime.now(datetime.timezone.utc)>=DEADLINE:
            atomic(BASE/'ACTIVATION_DECISION.json',dict(status='RESERVE_NOT_ACTIVATED_BEFORE_MINIMUM_WORK_DEADLINE',time=stamp(),
                no_formal_tasks_submitted=True,planned_GPU_work_still_has_priority=True),True)
            print('RESERVE_IL_SINGLE_CENTER_NOT_ACTIVATED',flush=True);return
        time.sleep(60)
    assert read(receipt)['status']=='PASS_SUPPLEMENT_IL_V2_COMBINED_REPORT'
    if datetime.datetime.now(datetime.timezone.utc)>=DEADLINE:
        atomic(BASE/'ACTIVATION_DECISION.json',dict(status='RESERVE_NOT_ACTIVATED_BEFORE_MINIMUM_WORK_DEADLINE',time=stamp(),no_formal_tasks_submitted=True),True);return
    assert __import__('socket').gethostname().startswith('dsw-')
    # The earlier full384 DSW training smoke is already complete at this gate;
    # this thread has no competing DSW GPU training to overlap.
    assert (ROOT/'supplement_20261106_e2e/IL_v2_full384/A_DSW_GATE.json').exists()
    import torch
    assert torch.cuda.device_count()==1
    while torch.cuda.mem_get_info()[0]<80*(1<<30):time.sleep(30)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    code=Path(__file__).parent;log=BASE/'DSW_FEEDBACK.log'
    with log.open('x') as stream:
        subprocess.run([sys.executable,'-u','-B',str(code/'b13_il_k1_feedback.py'),'worker','--K','1','--scope','DSW','--world','1','--rank','0','--fast'],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    assert read(FEEDBACK_BASE/'DSW_GATE.json')['K']==1
    atomic(BASE/'ACTIVATED.json',dict(status='ACTIVATED_RESERVE_IL_SINGLE_CENTER_AFTER_PLANNED_GPU_WORK',time=stamp(),
        planned_report=ref(receipt),deadline=DEADLINE.isoformat(),DSW=ref(FEEDBACK_BASE/'DSW_GATE.json')),True)
    dispatch();print('RESERVE_IL_SINGLE_CENTER_FORMAL_GRAPH_SUBMITTED',flush=True)
    while not (BASE/'CONFIGS.json').exists():time.sleep(10)
    while torch.cuda.mem_get_info()[0]<80*(1<<30):time.sleep(30)
    from b13_il_k1_workflow import A_smoke
    A_smoke();print('RESERVE_IL_SINGLE_CENTER_DSW_A_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['wait','gate','dispatch','report']);a=p.parse_args();globals()[a.action]()
