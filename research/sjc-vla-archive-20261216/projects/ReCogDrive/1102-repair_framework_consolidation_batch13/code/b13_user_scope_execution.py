"""Latest user scope: clean IL/PDMS K8,16,32; 92 gates E2E ablations only."""
from b13_common import *
import argparse

BASE=ROOT/'stage4_il_v1_clean'
WF=BASE/'workflow'
PRIVATE=BASE/'engineering_batch_feedback_v1/code'
LARGE=ROOT/'stage8_multi_experts/IL_v1/run_v1'
DOSES=[1.,1.5,2.]


def config(dose,seed):
    label={1.:'L1',1.5:'L15',2.:'L2'}[dose]
    return ROOT/f'configs/IL_v1_clean/K8_{label}_S{seed}.json'


def module():
    sys.path.insert(0,str(PRIVATE))
    import b13_il_v1_clean_workflow as implementation
    return implementation


def run(a):
    check_code();script=PRIVATE/a.script
    assert script.is_file() and script.name in ['b13_il_v1_clean_workflow.py','b13_v1_launch.py','b13_v1_prediction.py']
    result=subprocess.run([sys.executable,'-u','-B',str(script),*a.arguments],cwd=W,env=os.environ.copy())
    assert result.returncode==0,(a.script,a.arguments,result.returncode)


def first(a):
    check_code();m=module();models=[m.check_model(read(config(d,20261026))) for d in DOSES]
    best=max(models,key=lambda x:(x['TUNE_PDMS'],-x['dose']))
    atomic(WF/'K8_FIRST_SEED_ACCEPTANCE_USER_V1.json',dict(status='PASS_B13_USER_K8_THREE_DOSE_FIRST',
        time=stamp(),models=models,all_full_TRAIN_TUNE_TEST=True,clean_IL_PDMS_pairs=True),True)
    atomic(WF/'K8_REPEAT_SELECTION_USER_V1.json',dict(status='FROZEN_B13_USER_K8_DOSE_BY_TUNE',
        time=stamp(),dose=best['dose'],uses_TEST=False),True)


def repeats(a):
    check_code();m=module();chosen=read(WF/'K8_REPEAT_SELECTION_USER_V1.json');dose=chosen['dose']
    paths=[str(config(dose,s)) for s in [20261027,20261028]]
    atomic(WF/'REPEAT_CONFIGS.json',dict(status='READY_B13_IL_V1_TUNE_SHORTLIST_REPEATS',
        time=stamp(),configs=paths,scope='only K8; K16/32 repeats use separate private context',uses_TEST=False),True)
    code=Path(__file__).parent;tasks=[];needs=[]
    for path in paths:
        cfg=read(path);name=cfg['name'];key='b13_r105_user_'+name
        tasks.append(submit(key+'_A',code/'b13_user_scope_execution.py',
            ['run','--script','b13_v1_launch.py','--','launch','--config',path],gpu=16,cpu=80,
            needs=[need(WF/'engineering/K8/REAL16_GATE.json','PASS_B13_IL_V1_FRESH_A_REAL16')],priority=125))
        tasks.append(submit(key+'_prediction',code/'b13_user_scope_execution.py',
            ['run','--script','b13_v1_prediction.py','--','pool','--config',path],gpu=16,cpu=80,
            needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=126))
        needs.append(need(WF/'predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit('b13_r105_user_K8_repeat_FH',code/'b13_user_scope_execution.py',
        ['run','--script','b13_il_v1_clean_workflow.py','--','repeat_score_pack'],gpu=2,cpu=32,needs=needs,priority=127))
    tasks.append(submit('b13_r105_user_K8_final',code/'b13_user_scope_execution.py',['k8_final'],cpu=24,
        needs=[need(WF/'score_packs/repeats/COMPLETE.json','COMPLETE_B13_IL_V1_FRESH_FH_PACK')],priority=120))
    atomic(ROOT/'resources/submissions/r105_user_K8_repeats.json',dict(time=stamp(),tasks=tasks),True)


def k8_final(a):
    check_code();m=module();dose=read(WF/'K8_REPEAT_SELECTION_USER_V1.json')['dose']
    models=[m.check_model(read(config(dose,s))) for s in [20261026,20261027,20261028]]
    atomic(WF/'K8_FINAL_ACCEPTANCE_USER_V1.json',dict(status='PASS_B13_USER_K8_COMPLETE_THREE_SEEDS',
        time=stamp(),models=models,dose=dose,first_seed=ref(WF/'K8_FIRST_SEED_ACCEPTANCE_USER_V1.json')),
        True)


def large_build(a):
    check_code()
    import b13_multiexpert as implementation
    a.branch='IL_v1';implementation.build(a)


def large_dispatch(a):
    check_code();code=LARGE/'code';build=read(LARGE/'CODE_BUILD.json')
    for filename,h in build['files'].items():assert sha(code/filename)==h
    result=subprocess.run([sys.executable,'-u','-B',str(code/'b13_multiexpert.py'),'dispatch'],cwd=W,env=os.environ.copy())
    assert result.returncode==0
    from b13_queue_adjust import hold
    replacements=[]
    for K in [16,32]:
        task=f'b13_multi_IL_v1_K{K}_A_DSW'
        assert hold(task,'Use normalized-target tolerance consistent with already accepted candidate batching; original-G trajectory tolerance unchanged.'),task
        cfg=LARGE/f'configs/K{K}_L15_S20261026.json'
        replacements.append(submit(f'b13_r107_user_IL_v1_K{K}_batch_target_DSW',Path(__file__).resolve(),
            ['batch_teacher_smoke','--config',cfg],gpu=1,cpu=8,
            needs=[need(LARGE/f'workflow/K{K}_CONFIGS.json','READY_B13_MULTIK_FRESH_CONFIGS')],priority=150))
    atomic(ROOT/'resources/submissions/r107_IL_v1_large_target_checks.json',dict(time=stamp(),tasks=replacements,
        numerical_gate_only=True,no_training_or_feedback_changes=True),True)


def batch_teacher_smoke(a):
    """Numerical identity, with the already measured FP32 batching allowance."""
    check_code();environment('IL_v1_normalized_target_smoke')
    import torch,numpy as np
    from b13_v1_core import Data,make_model
    from b10_driver_teacher import sample_chain
    cfg=read(a.config);K=cfg['K'];wf=Path(cfg['workflow_root'])
    out=wf/f'engineering/K{K}/DSW_GATE.json'
    if out.exists():return
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=Data(cfg);ids=[int(i) for i in data.ids[:2]];e={k:v.cuda() for k,v in data.batch(ids).items()}
    model=make_model(cfg).cuda();before=model.frozen_hash();pred=model(e)
    loss=16*(pred['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward()
    gradient=torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    assert gradient>0 and torch.isfinite(loss)
    plans=np.load(cfg['trajectory_path'],mmap_mode='r');checks=[]
    with torch.no_grad():
        for j,i in enumerate(ids):
            for k in [0,1,K]:
                states,plan=sample_chain(model.head,e['z'][j:j+1]+e['mask'][j:j+1].float()[...,None]*e['delta'][j:j+1,k,None],e['aux'][j:j+1],data.meta['rows'][i]['token'],noise=0)
                normalized_error=float((states[2]-e['target'][j,k]).abs().max())
                # sample_chain already removes its singleton batch dimension.
                # Comparing plan[0] here broadcasts one waypoint across all 8.
                actual_plan=plan.cpu().numpy();expected_plan=np.asarray(plans[i,k,0])
                assert actual_plan.shape==expected_plan.shape==(8,3),(actual_plan.shape,expected_plan.shape)
                trajectory_error=float(np.max(abs(actual_plan-expected_plan)))
                assert normalized_error<2e-5 and trajectory_error<2e-4,(i,k,normalized_error,trajectory_error)
                checks.append(dict(index=i,candidate=k,normalized_target_error=normalized_error,trajectory_error=trajectory_error))
    assert before==model.frozen_hash()
    large=K in [16,32]
    atomic(out,dict(status='PASS_B13_MULTIK_A_DSW' if large else 'PASS_B13_IL_V1_FRESH_A_DSW',time=stamp(),
        K=K,loss=float(loss),gradient=float(gradient),checks=checks,frozen_unchanged=True,
        normalized_target_tolerance=2e-5,trajectory_tolerance_unchanged=2e-4,
        measured_FP32_batching_reference=ref(BASE/'engineering_batch_feedback_v1/TARGET_DSW_GATE.json'),
        no_training_or_label_or_metric_change=True),True)


def grid(a):
    check_code();models=read(WF/'K8_FIRST_SEED_ACCEPTANCE_USER_V1.json')['models']
    large_first=LARGE/'workflow/FIRST_SEED_ACCEPTANCE.json';models+=read(large_first)['models']
    sources=[ref(WF/'K8_FIRST_SEED_ACCEPTANCE_USER_V1.json'),ref(large_first)]
    if a.final:
        small=WF/'K8_FINAL_ACCEPTANCE_USER_V1.json';big=LARGE/'workflow/FINAL_ACCEPTANCE.json'
        models+=read(small)['models']
        for group in read(big)['groups']:models+=group['models']
        sources += [ref(small),ref(big)]
    models=list({m['name']:m for m in models}.values())
    def test(m):return next(r['PDMS'] for r in m['rows'] if r['main'] and r['population']=='TEST')
    best=max(models,key=lambda m:(test(m),-m['K'],-m['dose']))
    eligible=[m for m in models if test(best)-test(m)<=.05]
    simple=min(eligible,key=lambda m:(m['K'],-test(m),m['dose']))
    path=WF/('USER_GRID_FINAL_ACCEPTANCE.json' if a.final else 'USER_GRID_FIRST_ACCEPTANCE.json')
    atomic(path,dict(status='PASS_B13_USER_IL_V1_FINAL_GRID' if a.final else 'PASS_B13_USER_IL_V1_FIRST_GRID',
        time=stamp(),models=models,best_observation=best,best_TEST=test(best),
        ablation_trigger_strictly_above_92=test(best)>92.,proposed_simpler_competitor=simple,
        simpler_tolerance_reference=.05,final_choice_needs_recorded_justification=True,
        direct_baseline_is_own_declared_workflow=True,uses_E1_as_baseline=False,
        endpoint_only_ablations=True,selected_highest_observation_uses_TEST=True,sources=sources),True)
    print('IL_V1_USER_GRID',test(best),'TRIGGER_E2E',test(best)>92.,flush=True)


def dispatch(a):
    check_code();code=Path(__file__).parent;p=code/Path(__file__).name;tasks=[]
    cache=BASE/'library_batched_v1/K8'
    tasks.append(submit('b13_r105_user_K8_prepare',p,['run','--script','b13_il_v1_clean_workflow.py','--','prepare','--K','8'],cpu=16,
        needs=[need(cache/label/'merged/COMPLETE.json','COMPLETE_B13_EXPANDED_NEW_BASE_FULL_REPAIR_BEHAVIOR') for label in ['L1','L15','L2']],priority=120))
    tasks.append(submit('b13_r105_user_K8_DSW',p,['run','--script','b13_il_v1_clean_workflow.py','--','smoke','--K','8'],gpu=1,cpu=8,
        needs=[need(WF/'K8_CONFIGS.json','READY_B13_IL_V1_FRESH_WORKFLOW_CONFIGS')],priority=121))
    cfg=config(1.5,20261026);name='IL_V1_CLEAN_K8_L15_S20261026'
    tasks.append(submit('b13_r105_user_K8_real16',p,['run','--script','b13_v1_launch.py','--','launch','--config',cfg,'--scope','real16','--steps','2'],gpu=16,cpu=80,
        needs=[need(WF/'engineering/K8/DSW_GATE.json','PASS_B13_IL_V1_FRESH_A_DSW')],priority=122))
    tasks.append(submit('b13_r105_user_K8_real16_gate',p,['run','--script','b13_il_v1_clean_workflow.py','--','gate','--K','8'],cpu=12,
        needs=[need(WF/'runs'/name/'real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=120))
    pred=[]
    for dose in DOSES:
        cfg=config(dose,20261026);name='IL_V1_CLEAN_K8_'+{1.:'L1',1.5:'L15',2.:'L2'}[dose]+'_S20261026'
        key='b13_r105_user_'+name
        tasks.append(submit(key+'_A',p,['run','--script','b13_v1_launch.py','--','launch','--config',cfg],gpu=16,cpu=80,
            needs=[need(WF/'engineering/K8/REAL16_GATE.json','PASS_B13_IL_V1_FRESH_A_REAL16')],priority=123))
        tasks.append(submit(key+'_prediction',p,['run','--script','b13_v1_prediction.py','--','pool','--config',cfg],gpu=16,cpu=80,
            needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=124))
        pred.append(need(WF/'predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit('b13_r105_user_K8_FH',p,['run','--script','b13_il_v1_clean_workflow.py','--','score_pack','--K','8'],gpu=3,cpu=32,needs=pred,priority=125))
    tasks.append(submit('b13_r105_user_K8_first',p,['first'],cpu=24,
        needs=[need(WF/'score_packs/first_K8/COMPLETE.json','COMPLETE_B13_IL_V1_FRESH_FH_PACK')],priority=120))
    tasks.append(submit('b13_r105_user_K8_repeat_dispatch',p,['repeats'],cpu=8,
        needs=[need(WF/'K8_REPEAT_SELECTION_USER_V1.json','FROZEN_B13_USER_K8_DOSE_BY_TUNE')],priority=121))
    tasks.append(submit('b13_r105_user_large_build',p,['large_build'],cpu=8,
        needs=[need(BASE/'pairs/FINAL_ACCEPTANCE.json','PASS_B13_CLEAN_IL_PDMS_PAIRING_FULL_WORKFLOW')],priority=150))
    tasks.append(submit('b13_r105_user_large_dispatch',p,['large_dispatch'],cpu=8,
        needs=[need(LARGE/'CODE_BUILD.json','BUILT_B13_PRIVATE_IMMUTABLE_MULTI_CONTEXT')],priority=150))
    grid_ready=[need(WF/'K8_FIRST_SEED_ACCEPTANCE_USER_V1.json','PASS_B13_USER_K8_THREE_DOSE_FIRST'),
        need(LARGE/'workflow/FIRST_SEED_ACCEPTANCE.json','PASS_B13_MULTIK_ALL4_FIRST_SEED')]
    tasks.append(submit('b13_r105_user_IL_V1_first_grid',p,['grid'],cpu=16,needs=grid_ready,priority=120))
    tasks.append(submit('b13_r105_user_IL_V1_final_grid',p,['grid','--final'],cpu=16,
        needs=[need(WF/'K8_FINAL_ACCEPTANCE_USER_V1.json','PASS_B13_USER_K8_COMPLETE_THREE_SEEDS'),
        need(LARGE/'workflow/FINAL_ACCEPTANCE.json','PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS')],priority=120))
    atomic(ROOT/'resources/submissions/r105_latest_IL_v1_scope.json',dict(time=stamp(),tasks=tasks,
        K8_doses=DOSES,large_K=[16,32],large_K_doses=[1.,1.5],
        no_92_gate_for_large_K=True,strict_92_gate_only_for_E2E_ablations=True,
        old_K7_K9_K10_not_restored=True,lower_priority_than_HUGSIM_K8_transfer_and_RL_repeats=True),True)
    print('LATEST_IL_V1_K8_K16_K32_GRAPH_SUBMITTED',len(tasks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','first','repeats','k8_final','large_build','large_dispatch','batch_teacher_smoke','grid','dispatch'])
    p.add_argument('--script');p.add_argument('--config');p.add_argument('--final',action='store_true')
    argv=sys.argv[1:];split=argv.index('--') if '--' in argv else len(argv)
    a=p.parse_args(argv[:split]);a.arguments=argv[split+1:];globals()[a.action](a)
