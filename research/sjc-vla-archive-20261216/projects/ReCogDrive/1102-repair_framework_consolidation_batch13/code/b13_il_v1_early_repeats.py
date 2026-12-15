"""Schedule each K's declared repetitions as soon as that K's TUNE is ready.

The existing private training/prediction/scoring programs and configurations
stay immutable. This removes an unnecessary all-K barrier, not an experiment.
"""
from b13_common import *
import argparse

BASE=ROOT/'stage8_multi_experts/IL_v1/run_v1'
WF=BASE/'workflow'
CODE=BASE/'code'


def cfgpath(K,dose,seed):return BASE/f'configs/K{K}_{"L1" if dose==1. else "L15"}_S{seed}.json'
def chosen(K):return read(WF/f'EARLY_K{K}_REPEAT_SELECTION.json')


def audit(cfg):
    import b13_il_v1_clean_workflow as implementation
    implementation.BASE=BASE;implementation.WF=WF;implementation.config_path=cfgpath
    return implementation.check_model(cfg)


def select_and_queue(a):
    check_code();models=[audit(read(cfgpath(a.K,d,20261026))) for d in [1.,1.5]]
    best=max(models,key=lambda m:(m['TUNE_PDMS'],-m['dose']))
    target=WF/f'EARLY_K{a.K}_REPEAT_SELECTION.json'
    reservation_file=WF/f'A_PRECOMPUTE_RESERVATIONS_K{a.K}.json'
    reservations=read(reservation_file) if reservation_file.exists() else None
    if reservations:assert reservations['status']=='FROZEN_B13_UNLABELLED_A_PRECOMPUTE_RESERVATIONS'
    atomic(target,dict(status='FROZEN_B13_IL_V1_EARLY_PER_K_TUNE_SELECTION',time=stamp(),K=a.K,
        dose=best['dose'],TUNE_PDMS=best['TUNE_PDMS'],models=models,uses_TEST=False,
        precompute_reservations=ref(reservation_file) if reservations else None,
        same_per_K_selection_as_original_all4_barrier=True),True)
    tasks=[];pred=[];prefix=f'b13_r113_early_K{a.K}'
    for seed in [20261027,20261028]:
        path=cfgpath(a.K,best['dose'],seed);cfg=read(path);name=cfg['name']
        if reservations:
            from b13_queue_adjust import hold
            entry=next(e for e in reservations['models'] if e['dose']==best['dose'] and e['seed']==seed)
            assert entry['config']==ref(path)
            for operation,priority in [('A',149),('prediction',147)]:
                original=entry[operation+'_task'];task=read(POOL/'tasks'/f'{original}.json')
                expected_script=CODE/('b13_v1_launch.py' if operation=='A' else 'b13_v1_prediction.py')
                assert Path(task['script'])==expected_script and task['script_sha256']==sha(expected_script)
                if hold(original,'Promote selected, still-unclaimed precomputation after the unchanged full-TUNE dose choice; no duplicate writer'):
                    tasks.append(submit(prefix+f'_S{seed}_selected_{operation}',expected_script,task['arguments'],
                        gpu=task['resources']['gpu_count'],cpu=task['resources']['cpu_count'],needs=task['requires'],priority=priority))
            # Already-running/completed preparations remain the sole writers of
            # their original A and prediction paths. Existence is not completion;
            # the scoring task below still requires complete prediction receipts.
        else:
            tasks.append(submit(prefix+f'_S{seed}_A',CODE/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,
                needs=[need(target,'FROZEN_B13_IL_V1_EARLY_PER_K_TUNE_SELECTION'),
                    need(WF/f'engineering/K{a.K}/REAL16_GATE.json','PASS_B13_MULTIK_A_REAL16')],priority=149))
            tasks.append(submit(prefix+f'_S{seed}_prediction',CODE/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,
                needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=149))
        pred.append(need(WF/'predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit(prefix+'_FH',Path(__file__).resolve(),['score_pack','--K',a.K],gpu=2,cpu=32,
        needs=pred,priority=148))
    atomic(ROOT/f'resources/submissions/r113_early_K{a.K}_repeats.json',dict(time=stamp(),tasks=tasks,
        K=a.K,choice=ref(target),identical_private_training_and_prediction_scripts=True,
        identical_declared_seeds_and_budget=True,no_new_configuration=True),True)
    print('IL_V1_DECLARED_PER_K_REPEATS_UNBLOCKED',a.K,best['dose'],flush=True)


def precompute_reservations(a):
    """Use otherwise-idle nodes for the two possible, already-declared doses."""
    check_code();assert a.K==32;tasks=[];models=[]
    gate=WF/'engineering/K32/REAL16_GATE.json';assert read(gate)['status']=='PASS_B13_MULTIK_A_REAL16'
    build=read(BASE/'CODE_BUILD.json')
    for name in ['b13_v1_launch.py','b13_v1_train.py','b13_v1_prediction.py','b13_v1_core.py','b13_il_core.py']:
        assert sha(CODE/name)==build['files'][name]
    for dose in [1.,1.5]:
        for seed in [20261027,20261028]:
            path=cfgpath(32,dose,seed);cfg=read(path);name=cfg['name']
            assert cfg['K']==32 and cfg['seed']==seed and cfg['lambda_fixed']==dose and cfg['course']=='DIRECT3'
            assert cfg['epochs']==4 and cfg['teacher_count']==32768 and cfg['base_family']=='IL_V1'
            assert not (WF/'launches'/name/'formal').exists() and not (WF/'predictions'/name/'formal').exists()
            key=f'b13_r117_A_precompute_K32_{"L1" if dose==1. else "L15"}_S{seed}'
            A=submit(key+'_A',CODE/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,
                needs=[need(gate,'PASS_B13_MULTIK_A_REAL16')],priority=180)
            prediction=submit(key+'_prediction',CODE/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,
                needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=180)
            tasks += [A,prediction];models.append(dict(K=32,dose=dose,seed=seed,config=ref(path),A_task=A,prediction_task=prediction))
    manifest=WF/'A_PRECOMPUTE_RESERVATIONS_K32.json'
    atomic(manifest,dict(status='FROZEN_B13_UNLABELLED_A_PRECOMPUTE_RESERVATIONS',time=stamp(),models=models,
        only_existing_declared_configs=True,training_and_prediction_programs_unchanged=True,
        initialization='original IL G plus declared zero adapters, independent per seed',
        no_validation_or_TEST_labels_used_to_train_A=True,priority=180,first_seed_and_full_feedback_remain_higher_priority=True,
        no_FH_or_TEST_evaluation_for_unselected_repetitions=True,
        unused_precomputations_retained_and_charged_to_actual_exploration_cost=True),True)
    atomic(ROOT/'resources/submissions/r117_K32_A_precomputations.json',dict(time=stamp(),tasks=tasks,
        manifest=ref(manifest),purpose='Overlap declared A preparation with first-seed validation; neither a new hypothesis nor extra TEST selection candidates',
        no_fixed_node=True,one_training_process_per_card=True),True)
    print('K32_DECLARED_A_PREPARATIONS_RESERVED',len(models),flush=True)


def dispatch_precompute(a):
    check_code();from b13_queue_adjust import hold
    old='b13_r113_early_K32_select_repeats'
    assert hold(old,'Reuse declared per-dose A preparations while preserving the full-TUNE choice, identical initializations, teacher data, budget and selected scoring repetitions')
    p=Path(__file__).resolve();tasks=[]
    tasks.append(submit('b13_r117_K32_prepare_A_reservations',p,['precompute_reservations','--K','32'],cpu=16,
        needs=[need(WF/'K32_CONFIGS.json','READY_B13_MULTIK_FRESH_CONFIGS'),
            need(WF/'engineering/K32/REAL16_GATE.json','PASS_B13_MULTIK_A_REAL16')],priority=148))
    tasks.append(submit('b13_r117_K32_select_repeats_reuse_A',p,['select_and_queue','--K','32'],cpu=24,
        needs=[need(WF/'score_packs/first_K32/COMPLETE.json','COMPLETE_B13_MULTIK_SCORER_PACK'),
            need(WF/'A_PRECOMPUTE_RESERVATIONS_K32.json','FROZEN_B13_UNLABELLED_A_PRECOMPUTE_RESERVATIONS')],priority=148))
    atomic(ROOT/'resources/submissions/r117_K32_A_preparation_dispatch.json',dict(time=stamp(),tasks=tasks,
        old_unclaimed_selector_held=old,no_inflight_task_stopped=True,
        same_configurations_same_selected_FH_and_three_seed_reporting=True),True)


def score_pack(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==2
    paths=[cfgpath(a.K,chosen(a.K)['dose'],seed) for seed in [20261027,20261028]]
    folder=WF/f'score_packs/early_repeats_K{a.K}';folder.mkdir(parents=True,exist_ok=True);children=[]
    for j,path in enumerate(paths):
        cfg=read(path);name=cfg['name'];assert read(WF/'predictions'/name/'formal/COMPLETE.json')['scenes']==115434
        log=(folder/f'{name}.log').open('x')
        command=[sys.executable,'-u','-B',str(CODE/'b13_v1_score.py'),'--config',str(path)]
        children.append((subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT),log,name))
    errors=[]
    for child,log,name in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(name=name,returncode=rc))
    assert not errors,errors
    models=[audit(read(path)) for path in paths]
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_V1_EARLY_REPEAT_FH_PACK',time=stamp(),K=a.K,
        models=models,unchanged_private_scorer=ref(CODE/'b13_v1_score.py'),one_training_per_GPU=True),True)


def join(a):
    check_code();shortlist=read(WF/'SHORTLIST.json');assert not shortlist['uses_TEST'];parents=[]
    for K in [16,32]:
        item=next(g for g in shortlist['models'] if g['K']==K)
        assert item['dose']==chosen(K)['dose'] and abs(item['TUNE']-chosen(K)['TUNE_PDMS'])<1e-10
        source=WF/f'score_packs/early_repeats_K{K}/COMPLETE.json'
        assert read(source)['status']=='COMPLETE_B13_IL_V1_EARLY_REPEAT_FH_PACK';parents.append(ref(source))
    atomic(WF/'score_packs/repeats/COMPLETE.json',dict(status='COMPLETE_B13_MULTIK_SCORER_PACK',time=stamp(),
        source_per_K_packs=parents,all_four_repeated_models_complete=True,unchanged_training_math=True),True)
    result=subprocess.run([sys.executable,'-u','-B',str(CODE/'b13_multiexpert.py'),'final'],cwd=W,env=os.environ.copy())
    assert result.returncode==0,result.returncode


def dispatch(a):
    check_code();from b13_queue_adjust import hold
    old='b13_multi_IL_v1_repeat_dispatch'
    assert hold(old,'Remove all-K repetition scheduling barrier: choose same dose per K from its full TUNE, run identical declared seeds/programs earlier; join original final acceptance.'),old
    p=Path(__file__).resolve();tasks=[]
    for K in [16,32]:
        tasks.append(submit(f'b13_r113_early_K{K}_select_repeats',p,['select_and_queue','--K',K],cpu=24,
            needs=[need(WF/f'score_packs/first_K{K}/COMPLETE.json','COMPLETE_B13_MULTIK_SCORER_PACK')],priority=148))
    tasks.append(submit('b13_r113_early_multik_repeats_join',p,['join'],cpu=32,
        needs=[need(WF/'SHORTLIST.json','FROZEN_B13_MULTIK_ONE_DOSE_PER_K_BY_TUNE')]+[
            need(WF/f'score_packs/early_repeats_K{K}/COMPLETE.json','COMPLETE_B13_IL_V1_EARLY_REPEAT_FH_PACK') for K in [16,32]],priority=148))
    atomic(ROOT/'resources/submissions/r113_IL_v1_per_K_repetition_scheduling.json',dict(time=stamp(),tasks=tasks,
        original_unclaimed_dispatch_held=old,no_running_task_stopped=True,training_configs_programs_and_budgets_unchanged=True,
        final_selection_original_all4_TUNE_rule_preserved=True),True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['select_and_queue','score_pack','join','dispatch','precompute_reservations','dispatch_precompute']);parser.add_argument('--K',type=int,choices=[16,32])
    args=parser.parse_args();globals()[args.action](args)
