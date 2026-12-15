"""K9/K10 extension: same clean IL/PDMS kernels, streaming per-library workflow.

Keep the completed K8/16/32 acceptance immutable.  Only newly requested K9/K10
models and the eventual expanded reporting selection are written here.
"""
from b13_common import *
import argparse

SMALL=ROOT/'stage4_il_v1_clean'
BASE=SMALL/'extension_K9_K10_v1'
WF=BASE/'workflow'
CODE=SMALL/'engineering_batch_feedback_v1/code'
DOSES=[1.,1.5,2.]
SEEDS=[20261026,20261027,20261028]


def label(d):return {1.:'L1',1.5:'L15',2.:'L2'}[float(d)]
def config(K,dose,seed):return BASE/f'configs/K{K}_{label(dose)}_S{seed}.json'
def model_name(K,dose,seed):return f'IL_V1_EXT_K{K}_{label(dose)}_S{seed}'
def feedback(K,dose):return SMALL/f'library_batched_v1/K{K}/{label(dose)}/merged/COMPLETE.json'


def check(cfg):
    import b13_il_v1_clean_workflow as original
    original.BASE=SMALL;original.WF=WF;original.config_path=config
    return original.check_model(cfg)


def prepare(a):
    check_code();proof=feedback(a.K,a.dose);done=read(proof)
    assert done['scenes']==115434 and done['K']==a.K and done['teacher_count']==32768 and done['lambda_fixed']==a.dose
    template=ROOT/'configs/IL_v1_clean/K8_L15_S20261026.json';source=read(template);paths=[]
    for seed in SEEDS:
        cfg=dict(source,name=model_name(a.K,a.dose,seed),K=a.K,lambda_fixed=a.dose,seed=seed,
            workflow_root=str(WF),behavior_teacher=str(proof),delta_path=done['delta_path'],
            trajectory_path=done['trajectory_path'],components_path=done['components_path'],
            source_experts=ref(SMALL/f'library_batched_v1/K{a.K}/{label(a.dose)}/BANK_SELECTION.json'),
            extension_protocol=ref(BASE/'PLAN.md'),same_training_template=ref(template))
        assert cfg['base_family']=='IL_V1' and cfg['course']=='DIRECT3' and cfg['epochs']==4
        path=config(a.K,a.dose,seed);atomic(path,cfg,True);paths.append(ref(path))
    atomic(WF/f'K{a.K}_{label(a.dose)}_CONFIGS.json',dict(status='READY_B13_IL_SMALLK_EXTENSION_CONFIGS',time=stamp(),
        K=a.K,dose=a.dose,configs=paths,same_initialization_and_budget=True),True)


def smoke(a):
    check_code();environment(f'IL_v1_smallK_extension/DSW/K{a.K}')
    # Validate the exact immutable numerical implementation used by formal A.
    sys.path.insert(0,str(CODE))
    import b13_v1_core
    sys.path.remove(str(CODE))
    # The corrected check already accepts measured FP32 candidate batching
    # roundoff; it does not change teacher states or training mathematics.
    import b13_user_scope_execution as original
    original.batch_teacher_smoke(argparse.Namespace(config=str(config(a.K,1.5,SEEDS[0]))))


def gate(a):
    check_code();run=WF/'runs'/model_name(a.K,1.5,SEEDS[0])/'real16';checks=[]
    assert read(run/'COMPLETE.json')['engineering_only']
    for epoch in range(1,5):
        folder=run/f'epoch{epoch}';r=read(folder/'COMPLETE.json')
        ranks=[read(folder/f'rank{i:02d}_FINAL.json') for i in range(16)]
        exposures=[read(folder/f'rank{i:02d}_EXPOSURE.json') for i in range(16)]
        assert r['engineering_only'] and r['calls']==3 and len({v['weights_sha256'] for v in ranks})==1
        assert len({i for row in exposures for i in row['indices']})==32 and any(t['gradient']>0 for t in r['trace'])
        checks.append(dict(epoch=epoch,ranks=16,calls=3,first_global_batch=32))
    atomic(WF/f'engineering/K{a.K}/REAL16_GATE.json',dict(status='PASS_B13_IL_SMALLK_EXTENSION_REAL16',time=stamp(),K=a.K,checks=checks),True)


def score_pack(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    phase='first' if a.phase=='first' else 'repeats'
    chosen=read(WF/f'K{a.K}_REPEAT_SELECTION.json') if phase=='repeats' else None
    paths=[config(a.K,d,SEEDS[0]) for d in DOSES] if phase=='first' else [config(a.K,chosen['dose'],s) for s in SEEDS[1:]]
    assert len(devices)==len(paths);folder=WF/f'score_packs/{phase}_K{a.K}';folder.mkdir(parents=True,exist_ok=True);children=[]
    for j,path in enumerate(paths):
        cfg=read(path);assert read(WF/'predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434
        log=(folder/f'{cfg["name"]}.log').open('x')
        process=subprocess.Popen([sys.executable,'-u','-B',str(CODE/'b13_v1_score.py'),'--config',str(path)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT)
        children.append((process,log,path))
    errors=[]
    for process,log,path in children:
        rc=process.wait();log.close()
        if rc:errors.append(dict(config=str(path),returncode=rc))
    assert not errors,errors
    models=[check(read(p)) for p in paths]
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_SMALLK_EXTENSION_SCORER_PACK',time=stamp(),models=models,K=a.K,phase=phase),True)


def first(a):
    check_code();models=[check(read(config(a.K,d,SEEDS[0]))) for d in DOSES]
    best=max(models,key=lambda m:(m['TUNE_PDMS'],-m['dose']))
    atomic(WF/f'K{a.K}_FIRST_ACCEPTANCE.json',dict(status='PASS_B13_IL_SMALLK_EXTENSION_FIRST_THREE_DOSES',time=stamp(),K=a.K,models=models,full_TRAIN_TUNE_TEST=True),True)
    atomic(WF/f'K{a.K}_REPEAT_SELECTION.json',dict(status='FROZEN_B13_IL_SMALLK_DOSE_BY_FULL_TUNE',time=stamp(),K=a.K,dose=best['dose'],TUNE=best['TUNE_PDMS'],uses_TEST=False),True)


def repeats(a):
    check_code();selected=read(WF/f'K{a.K}_REPEAT_SELECTION.json');tasks=[];pred=[];p=Path(__file__).resolve()
    for seed in SEEDS[1:]:
        path=config(a.K,selected['dose'],seed);name=read(path)['name'];prefix='b13_r120_'+name
        tasks.append(submit(prefix+'_A',CODE/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,
            needs=[need(WF/f'engineering/K{a.K}/REAL16_GATE.json','PASS_B13_IL_SMALLK_EXTENSION_REAL16')],priority=12))
        tasks.append(submit(prefix+'_prediction',CODE/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,
            needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=10))
        pred.append(need(WF/'predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit(f'b13_r120_K{a.K}_repeat_FH',p,['score_pack','--K',a.K,'--phase','repeats'],gpu=2,cpu=32,needs=pred,priority=9))
    atomic(ROOT/f'resources/submissions/r120_K{a.K}_extension_repeats.json',dict(time=stamp(),tasks=tasks,selection=ref(WF/f'K{a.K}_REPEAT_SELECTION.json')),True)


def final(a):
    check_code();import numpy as np
    groups=[];models=[]
    for K in [9,10]:
        dose=read(WF/f'K{K}_REPEAT_SELECTION.json')['dose'];members=[check(read(config(K,dose,s))) for s in SEEDS];statistics={}
        for pop in ['TRAIN','TUNE','TEST']:
            rows=[next(r for r in m['rows'] if r['main'] and r['population']==pop) for m in members]
            v=np.array([r['PDMS'] for r in rows]);base=rows[0]['Base_PDMS']
            statistics[pop]=dict(mean=float(v.mean()),training_seed_SD=float(v.std(ddof=1)),values=v.tolist(),Base_PDMS=base,delta=float(v.mean()-base),Oracle_PDMS=rows[0]['Oracle_PDMS'])
        groups.append(dict(K=K,dose=dose,models=members,statistics=statistics))
        models+=read(WF/f'K{K}_FIRST_ACCEPTANCE.json')['models']+members
    models=list({m['name']:m for m in models}.values());assert len(models)==10
    atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_IL_V1_K9_K10_FULL_THREE_SEED_EXTENSION',time=stamp(),groups=groups,models=models,
        full_TRAIN_TUNE_TEST=True,all_same_declared_initialization_and_budget=True,old_K8_K16_K32_unchanged=True),True)
    old=read(SMALL/'workflow/MAIN_SELECTION.json');expanded=old['groups']+groups
    chosen=max(expanded,key=lambda g:(g['statistics']['TUNE']['mean'],-g['K'],-g['dose']))
    representative=max(chosen['models'],key=lambda m:(m['TUNE_PDMS'],-m['seed']))
    old_grid=read(SMALL/'workflow/USER_GRID_FINAL_ACCEPTANCE.json');allmodels=old_grid['models']+models
    assert len(allmodels)==23
    def value(m):return next(r['PDMS'] for r in m['rows'] if r['main'] and r['population']=='TEST')
    best=max(allmodels,key=lambda m:(value(m),-m['K'],-m['dose'],-m['seed']))
    atomic(BASE/'EXPANDED_MAIN_SELECTION.json',dict(status='FROZEN_B13_IL_V1_EXPANDED_K_BY_REPEATED_TUNE',time=stamp(),K=chosen['K'],dose=chosen['dose'],
        representative=representative,statistics=chosen['statistics'],groups=sorted(expanded,key=lambda g:g['K']),models=allmodels,
        uses_TEST=False,highest_TEST_observation=best,highest_TEST=value(best),highest_observation_uses_TEST=True,
        conditional_E2E_trigger_strictly_above92=value(best)>92.,previous_selection=ref(SMALL/'workflow/MAIN_SELECTION.json'),extension=ref(BASE/'ACCEPTANCE.json')),True)
    print('SMALLK_EXTENSION_ACCEPTED',[(g['K'],g['dose'],g['statistics']['TEST']['mean']) for g in groups],flush=True)


def dispatch(a):
    check_code();tasks=[];p=Path(__file__).resolve()
    for K in [9,10]:
        for dose in DOSES:
            lab=label(dose);cfg=config(K,dose,SEEDS[0]);name=model_name(K,dose,SEEDS[0])
            tasks.append(submit(f'b13_r120_K{K}_{lab}_config',p,['prepare','--K',K,'--dose',dose],cpu=16,
                needs=[need(feedback(K,dose),'COMPLETE_B13_EXPANDED_NEW_BASE_FULL_REPAIR_BEHAVIOR')],priority=5))
        cfg=config(K,1.5,SEEDS[0]);name=model_name(K,1.5,SEEDS[0])
        tasks.append(submit(f'b13_r120_K{K}_A_DSW',p,['smoke','--K',K],gpu=1,cpu=8,
            needs=[need(WF/f'K{K}_L15_CONFIGS.json','READY_B13_IL_SMALLK_EXTENSION_CONFIGS')],priority=6))
        tasks.append(submit(f'b13_r120_K{K}_A_real16',CODE/'b13_v1_launch.py',['launch','--config',cfg,'--scope','real16','--steps',2],gpu=16,cpu=80,
            needs=[need(WF/f'engineering/K{K}/DSW_GATE.json','PASS_B13_IL_V1_FRESH_A_DSW')],priority=7))
        tasks.append(submit(f'b13_r120_K{K}_A_real16_gate',p,['gate','--K',K],cpu=16,
            needs=[need(WF/'runs'/name/'real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=5))
        predictions=[]
        for dose in DOSES:
            cfg=config(K,dose,SEEDS[0]);name=model_name(K,dose,SEEDS[0]);lab=label(dose)
            tasks.append(submit(f'b13_r120_{name}_A',CODE/'b13_v1_launch.py',['launch','--config',cfg],gpu=16,cpu=80,
                needs=[need(WF/f'engineering/K{K}/REAL16_GATE.json','PASS_B13_IL_SMALLK_EXTENSION_REAL16'),need(WF/f'K{K}_{lab}_CONFIGS.json','READY_B13_IL_SMALLK_EXTENSION_CONFIGS')],priority=12))
            tasks.append(submit(f'b13_r120_{name}_prediction',CODE/'b13_v1_prediction.py',['pool','--config',cfg],gpu=16,cpu=80,
                needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=10))
            predictions.append(need(WF/'predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
        tasks.append(submit(f'b13_r120_K{K}_first_FH',p,['score_pack','--K',K,'--phase','first'],gpu=3,cpu=40,needs=predictions,priority=9))
        tasks.append(submit(f'b13_r120_K{K}_first_accept',p,['first','--K',K],cpu=24,
            needs=[need(WF/f'score_packs/first_K{K}/COMPLETE.json','COMPLETE_B13_IL_SMALLK_EXTENSION_SCORER_PACK')],priority=5))
        tasks.append(submit(f'b13_r120_K{K}_repeat_dispatch',p,['repeats','--K',K],cpu=12,
            needs=[need(WF/f'K{K}_REPEAT_SELECTION.json','FROZEN_B13_IL_SMALLK_DOSE_BY_FULL_TUNE')],priority=5))
    tasks.append(submit('b13_r120_K9K10_extension_final',p,['final'],cpu=32,
        needs=[need(WF/f'score_packs/repeats_K{K}/COMPLETE.json','COMPLETE_B13_IL_SMALLK_EXTENSION_SCORER_PACK') for K in [9,10]],priority=5))
    atomic(ROOT/'resources/submissions/r120_IL_v1_K9K10_workflow.json',dict(time=stamp(),tasks=tasks,extension_plan=ref(BASE/'PLAN.md'),streaming_config_per_completed_library=True,old_completed_scope_not_modified=True),True)
    print('SMALLK_EXTENSION_WORKFLOW_SUBMITTED',len(tasks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','gate','score_pack','first','repeats','final','dispatch'])
    p.add_argument('--K',type=int,choices=[9,10]);p.add_argument('--dose',type=float,default=1.5,choices=DOSES);p.add_argument('--phase',default='first',choices=['first','repeats'])
    a=p.parse_args();globals()[a.action](a)
