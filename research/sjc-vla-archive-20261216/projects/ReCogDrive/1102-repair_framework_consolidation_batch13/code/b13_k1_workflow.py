"""Fresh two-candidate workflows and complete native-core K1 comparison."""
from b13_common import *
from b13_k1_fit import BASE
from b13_k1_feedback import specs
import argparse

WF=BASE/'workflow';FAMILIES=['mean','centroid','ot','mlp256','mlp512'];DOSES=[1.,1.5,2.];SEEDS=[20261026,20261027,20261028]


def label(dose):return {1.:'L1',1.5:'L15',2.:'L2'}[float(dose)]
def config(family,dose,seed):return BASE/f'configs/{family}_{label(dose)}_S{seed}.json'
def name(family,dose,seed):return f'K1_NATIVE_{family}_{label(dose)}_S{seed}'


def prepare(a):
    check_code();source=ROOT/'configs/native_core_space_v1/NATIVE_D64_S20261026.json';template=read(source);paths=[]
    for family in FAMILIES:
        for dose in DOSES:
            proof=BASE/f'libraries/{family}_{label(dose)}/COMPLETE.json';feedback=read(proof)
            assert feedback['K']==1 and feedback['scenes']==115434
            for seed in SEEDS:
                cfg=dict(template,name=name(family,dose,seed),K=1,seed=seed,lambda_fixed=dose,library=family+'_'+label(dose),
                    workflow_root=str(WF),behavior_teacher=str(proof),delta_path=feedback['delta_path'],trajectory_path=feedback['trajectory_path'],
                    components_path=feedback['components_path'],teacher_count=32768,own_true_feedback=ref(proof),
                    K1_protocol=ref(BASE/'PLAN.md'),source_native_protocol=ref(BASE/'SOURCE_ACCEPTANCE.json'))
                atomic(config(family,dose,seed),cfg,True);paths.append(str(config(family,dose,seed)))
    atomic(WF/'CONFIGS.json',dict(status='READY_B13_K1_NATIVE_WORKFLOW_CONFIGS',time=stamp(),configs=paths,
        same_declared_RL_initialization_as_native_core=True,each_model_only_Base_and_one_expert=True),True)


def smoke(a):
    environment('K1_A_DSW');check_code();import numpy as np,torch
    from b13_v1_core import Data,make_model
    from b10_driver_teacher import sample_chain
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=[]
    for family in ['mean','mlp512']:
        cfg=read(config(family,1.5,SEEDS[0]));data=Data(cfg);ids=data.ids[:2].tolist();e={k:v.cuda() for k,v in data.batch(ids).items()}
        model=make_model(cfg).cuda();before=model.frozen_hash();o=model(e);loss=16*(o['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True);assert gradient>0
        plans=np.load(cfg['trajectory_path'],mmap_mode='r')
        with torch.no_grad():
            for j,i in enumerate(ids):
                for k in [0,1]:
                    states,plan=sample_chain(model.head,e['z'][j:j+1]+e['mask'][j:j+1].float()[...,None]*e['delta'][j:j+1,k,None],e['aux'][j:j+1],data.meta['rows'][i]['token'],noise=0)
                    state_error=float((states[2]-e['target'][j,k]).abs().max());error=float(np.max(abs(plan.cpu().numpy()-plans[i,k,0])))
                    assert state_error<2e-5 and error<2e-4
                    rows.append(dict(family=family,index=i,candidate=k,state_error=state_error,trajectory_error=error))
        assert before==model.frozen_hash();del model,e
        torch.cuda.empty_cache()
    atomic(WF/'DSW_GATE.json',dict(status='PASS_B13_K1_NATIVE_A_DSW',time=stamp(),checks=rows,gradients_checked=True),True)


def real16_gate(a):
    check_code();checks=[];run=WF/'runs'/name('mlp512',1.5,SEEDS[0])/'real16'
    assert read(run/'COMPLETE.json')['engineering_only']
    for epoch in range(1,5):
        folder=run/f'epoch{epoch}';d=read(folder/'COMPLETE.json');rr=[read(folder/f'rank{r:02d}_FINAL.json') for r in range(16)];ee=[read(folder/f'rank{r:02d}_EXPOSURE.json') for r in range(16)]
        assert len({r['weights_sha256'] for r in rr})==1 and d['calls']==3 and any(t['gradient']>0 for t in d['trace'])
        assert len({i for r in ee for i in r['indices']})==32;checks.append(dict(epoch=epoch,ranks=16,global_batch=32))
    atomic(WF/'REAL16_GATE.json',dict(status='PASS_B13_K1_NATIVE_A_REAL16',time=stamp(),checks=checks),True)


def check(cfg):
    import numpy as np
    score=WF/'scorers'/cfg['name']/'formal';done=read(score/'COMPLETE.json');assert not done['engineering_only']
    curves=[read(score/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)];best=max(curves,key=lambda r:(r['PDMS'],-r['epoch']));epoch=best['epoch']
    assert done['main_epoch']==read(score/'SELECTION.json')['epoch']==epoch
    initial=read(score/'INITIALIZATION.json');assert initial['no_historical_learned_init'] and initial['views']=='current front only'
    assert cfg['base_family']=='FRONT_CONTROL' and cfg['K']==1 and cfg['teacher_count']==32768 and cfg['no_CEM'] and cfg['no_synthetic']
    for e in range(1,5):
        path=WF/'runs'/cfg['name']/f'formal/epoch{e}';trained=read(path/'COMPLETE.json');ranks=[read(path/f'rank{r:02d}_FINAL.json') for r in range(16)]
        assert trained['exposed']==32768 and trained['calls']==3 and not trained['engineering_only'] and len({r['weights_sha256'] for r in ranks})==1
        assert any(t['gradient']>0 for t in trained['trace'])
        scored=read(score/f'epoch{e}/COMPLETE.json');assert scored['exposed']==85813 and any(t['gradient']>0 for t in scored['trace'])
    pred=read(WF/'predictions'/cfg['name']/'formal/COMPLETE.json');assert pred['scenes']==115434 and not pred['engineering_only'] and not pred['uses_actual_nine_trajectories_as_input']
    proof=read(cfg['behavior_teacher']);raw=np.load(proof['components_path'],mmap_mode='r');manifest=read(BASE/'CASES.json');rows=[]
    for ep in sorted({epoch,4}):
        for pop in ['TRAIN','TUNE','TEST']:
            if ep!=epoch and pop=='TRAIN':continue
            path=score/f'epoch{ep}/evaluation/{pop}/COMPLETE.json';d=read(path);z=np.load(d['result']['path']);ids=np.array(manifest['indices'][pop])
            assert np.array_equal(ids,z['indices']) and z['scores'].shape==(len(ids),2)
            choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice'])
            selected=np.asarray(raw[ids,choice,:,0])*100;baseline=np.asarray(raw[ids,0,:,0])*100
            assert np.max(abs(selected-z['selected_per_noise']))<1e-10 and abs(float(selected.mean())-d['PDMS'])<1e-10
            oracle=np.asarray(raw[ids,...,0]).mean(2).max(1)*100
            rows.append(dict(population=pop,epoch=ep,main=ep==epoch,PDMS=float(selected.mean()),Base_PDMS=float(baseline.mean()),
                delta=float((selected-baseline).mean()),Oracle_PDMS=float(oracle.mean()),source=ref(path)))
    return dict(name=cfg['name'],family=cfg['library'].rsplit('_',1)[0],dose=cfg['lambda_fixed'],seed=cfg['seed'],epoch=epoch,TUNE=best['PDMS'],rows=rows,config=ref(BASE/'configs'/f'{cfg["library"]}_S{cfg["seed"]}.json'))


def score_pack(a):
    check_code();paths=read(WF/'CONFIGS.json')['configs']
    if a.phase=='first':paths=[p for p in paths if read(p)['seed']==SEEDS[0]]
    else:
        chosen=read(WF/'REPEAT_SELECTION.json')['families'];paths=[str(config(family,chosen[family],seed)) for family in FAMILIES for seed in SEEDS[1:]]
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==len(paths)
    folder=WF/'score_packs'/a.phase;folder.mkdir(parents=True,exist_ok=True);children=[]
    for j,path in enumerate(paths):
        cfg=read(path);assert read(WF/'predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434
        log=(folder/(cfg['name']+'.log')).open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',path],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,path))
    failures=[]
    for child,log,path in children:
        rc=child.wait();log.close()
        if rc:failures.append(dict(path=path,returncode=rc))
    assert not failures,failures
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_K1_NATIVE_SCORE_PACK',time=stamp(),phase=a.phase,models=[check(read(p)) for p in paths],one_training_process_per_card=True),True)


def first(a):
    check_code();models=[check(read(config(f,d,SEEDS[0]))) for f in FAMILIES for d in DOSES];chosen={}
    for family in FAMILIES:
        model=max([r for r in models if r['family']==family],key=lambda r:(r['TUNE'],-r['dose']));chosen[family]=model['dose']
    atomic(WF/'FIRST_ACCEPTANCE.json',dict(status='PASS_B13_K1_ALL_FIFTEEN_FIRST_WORKFLOWS',time=stamp(),models=models),True)
    atomic(WF/'REPEAT_SELECTION.json',dict(status='FROZEN_B13_K1_DOSE_PER_FAMILY_BY_FULL_TUNE',time=stamp(),families=chosen,uses_TEST=False),True)


def repeats(a):
    check_code();p=Path(__file__).resolve();code=p.parent;chosen=read(WF/'REPEAT_SELECTION.json')['families'];tasks=[];needs=[]
    for family in FAMILIES:
        dose=chosen[family]
        for seed in SEEDS[1:]:
            path=config(family,dose,seed);model=name(family,dose,seed);prefix='b13_k1_'+model
            tasks.append(submit(prefix+'_A',code/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,needs=[need(WF/'REAL16_GATE.json','PASS_B13_K1_NATIVE_A_REAL16')],priority=70))
            tasks.append(submit(prefix+'_pred',code/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,needs=[need(WF/'runs'/model/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=65))
            needs.append(need(WF/'predictions'/model/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit('b13_k1_repeated_FH',p,['score_pack','--phase','repeats'],gpu=10,cpu=150,needs=needs,priority=60))
    tasks.append(submit('b13_k1_final_acceptance',p,['final'],cpu=32,needs=[need(WF/'score_packs/repeats/COMPLETE.json','COMPLETE_B13_K1_NATIVE_SCORE_PACK')],priority=55))
    atomic(ROOT/'resources/submissions/k1_native_repeats.json',dict(time=stamp(),tasks=tasks),True)


def final(a):
    check_code();import numpy as np
    chosen=read(WF/'REPEAT_SELECTION.json')['families'];groups=[]
    for family in FAMILIES:
        models=[check(read(config(family,chosen[family],seed))) for seed in SEEDS];statistics={}
        for pop in ['TRAIN','TUNE','TEST']:
            rows=[next(r for r in m['rows'] if r['main'] and r['population']==pop) for m in models];v=np.array([r['PDMS'] for r in rows]);base=rows[0]['Base_PDMS']
            statistics[pop]=dict(mean=float(v.mean()),training_seed_SD=float(v.std(ddof=1)),values=v.tolist(),Base_PDMS=base,delta=float(v.mean()-base),Oracle_PDMS=rows[0]['Oracle_PDMS'])
        groups.append(dict(family=family,dose=chosen[family],models=models,statistics=statistics))
    selected=max(groups,key=lambda r:(r['statistics']['TUNE']['mean'],r['family']))
    models=read(WF/'FIRST_ACCEPTANCE.json')['models']+[m for g in groups for m in g['models']];models=list({m['name']:m for m in models}.values());assert len(models)==25
    core=read(ROOT/'stage2_strength/ACCEPTANCE.json');reference={r['population']:r for r in core['summary'] if r['dose']=='L15'}
    atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_K1_NATIVE_RL_COMPLETE_COMPARISON',time=stamp(),groups=groups,models=models,
        main_family=selected['family'],main_dose=selected['dose'],main_statistics=selected['statistics'],uses_TEST_to_choose=False,
        formal_K8=reference,formal_core_source=ref(ROOT/'stage2_strength/ACCEPTANCE.json'),direct_reference_is_92_4074_native_not_E1=True,
        scientific_scope='one global operator vs formal native mixture, with stronger K1 MLP capacity and optimization; not a proof of universal K1 impossibility'),True)


def dispatch(a):
    check_code();code=Path(__file__).parent;p=Path(__file__).resolve();tasks=[]
    prior=ROOT/'stage4_il_v1_clean/extension_K9_K10_v1/report_merge_v1/REPORT_MERGE_ACCEPTANCE.json'
    tasks.append(submit('b13_k1_native_sources',code/'b13_k1_fit.py',['prepare'],cpu=16,needs=[need(prior,'PASS_B13_IL_V1_K9_K10_MERGED_ORIGINAL_REPORT')],priority=55))
    source=need(BASE/'SOURCE_ACCEPTANCE.json','PASS_B13_K1_NATIVE_RL_SOURCE_IDENTITY')
    tasks.append(submit('b13_k1_inner_analytic',code/'b13_k1_fit.py',['analytic','--stage','INNER'],cpu=8,needs=[source],priority=55))
    tasks.append(submit('b13_k1_inner_MLP',code/'b13_k1_fit.py',['packed','--stage','INNER'],cpu=16,needs=[source],priority=56))
    tasks.append(submit('b13_k1_inner_bank',code/'b13_k1_fit.py',['bank','--stage','INNER'],cpu=12,needs=[need(BASE/'fit/INNER/analytic/COMPLETE.json','FITTED_B13_K1_NATIVE_ANALYTIC_OPERATORS'),need(BASE/'fit/INNER/MLP_PACK.json','FITTED_B13_K1_NATIVE_MLP_PACK')],priority=55))
    for stage,tag in [('INNER','CAL'),('ALLTRAIN','full')]:
        bank=need(BASE/f'fit/{stage}/BANK.json','FROZEN_B13_K1_NATIVE_OPERATOR_MENU')
        tasks.append(submit('b13_k1_'+tag+'_DSW',code/'b13_k1_feedback.py',['worker','--scope','DSW'+tag],gpu=1,cpu=8,needs=[bank],priority=56))
        tasks.append(submit('b13_k1_'+tag+'_DSW_gate',code/'b13_k1_feedback.py',['gate','--scope','DSW'+tag],cpu=8,needs=[need(BASE/f'feedback/DSW{tag}/workers/000/COMPLETE.json','COMPLETE_B13_K1_FEEDBACK_RANK')],priority=55))
        tasks.append(submit('b13_k1_'+tag+'_real16',code/'b13_k1_feedback.py',['pool','--scope','real16'+tag,'--world',64],gpu=16,cpu=160,needs=[need(BASE/f'feedback/DSW{tag}/GATE.json','PASS_B13_K1_FEEDBACK_DSW')],priority=57))
        tasks.append(submit('b13_k1_'+tag+'_real16_gate',code/'b13_k1_feedback.py',['gate','--scope','real16'+tag],cpu=12,needs=[need(BASE/f'feedback/real16{tag}/pools/00/COMPLETE.json','COMPLETE_B13_K1_FEEDBACK_POOL')],priority=55))
        pools=1 if tag=='CAL' else 8;world=64 if tag=='CAL' else 512
        for q in range(pools):tasks.append(submit('b13_k1_'+tag+f'_pool{q}',code/'b13_k1_feedback.py',['pool','--scope',tag,'--pool',q,'--world',world],gpu=16,cpu=160,needs=[need(BASE/f'feedback/real16{tag}/GATE.json','PASS_B13_K1_FEEDBACK_REAL16')],priority=60))
    tasks.append(submit('b13_k1_CAL_select',code/'b13_k1_feedback.py',['select'],cpu=16,needs=[need(BASE/'feedback/CAL/pools/00/COMPLETE.json','COMPLETE_B13_K1_FEEDBACK_POOL')],priority=55))
    selected=need(BASE/'CAL_SELECTION.json','FROZEN_B13_K1_PARAMETERS_BY_ORIGINAL_CAL')
    tasks.append(submit('b13_k1_full_analytic',code/'b13_k1_fit.py',['analytic','--stage','ALLTRAIN'],cpu=8,needs=[selected],priority=55))
    tasks.append(submit('b13_k1_full_MLP',code/'b13_k1_fit.py',['packed','--stage','ALLTRAIN'],cpu=12,needs=[selected],priority=56))
    tasks.append(submit('b13_k1_full_bank',code/'b13_k1_fit.py',['bank','--stage','ALLTRAIN'],cpu=12,needs=[need(BASE/'fit/ALLTRAIN/analytic/COMPLETE.json','FITTED_B13_K1_NATIVE_ANALYTIC_OPERATORS'),need(BASE/'fit/ALLTRAIN/MLP_PACK.json','FITTED_B13_K1_NATIVE_MLP_PACK')],priority=55))
    tasks.append(submit('b13_k1_full_merge',code/'b13_k1_feedback.py',['merge'],cpu=32,needs=[need(BASE/f'feedback/full/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_K1_FEEDBACK_POOL') for q in range(8)],priority=55))
    tasks.append(submit('b13_k1_workflow_configs',p,['prepare'],cpu=16,needs=[need(BASE/'LIBRARIES_READY.json','COMPLETE_B13_K1_FIFTEEN_SINGLE_EXPERT_LIBRARIES')],priority=55))
    ready=need(WF/'CONFIGS.json','READY_B13_K1_NATIVE_WORKFLOW_CONFIGS')
    tasks.append(submit('b13_k1_A_DSW',p,['smoke'],gpu=1,cpu=8,needs=[ready],priority=56))
    tasks.append(submit('b13_k1_A_real16',code/'b13_v1_launch.py',['launch','--config',config('mlp512',1.5,SEEDS[0]),'--scope','real16','--steps',2],gpu=16,cpu=80,needs=[need(WF/'DSW_GATE.json','PASS_B13_K1_NATIVE_A_DSW')],priority=57))
    tasks.append(submit('b13_k1_A_real16_gate',p,['real16_gate'],cpu=12,needs=[need(WF/'runs'/name('mlp512',1.5,SEEDS[0])/'real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=55))
    predictions=[]
    for family in FAMILIES:
        for dose in DOSES:
            cfg=config(family,dose,SEEDS[0]);model=name(family,dose,SEEDS[0]);prefix='b13_k1_'+model
            tasks.append(submit(prefix+'_A',code/'b13_v1_launch.py',['launch','--config',cfg],gpu=16,cpu=80,needs=[need(WF/'REAL16_GATE.json','PASS_B13_K1_NATIVE_A_REAL16')],priority=70))
            tasks.append(submit(prefix+'_pred',code/'b13_v1_prediction.py',['pool','--config',cfg],gpu=16,cpu=80,needs=[need(WF/'runs'/model/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=65))
            predictions.append(need(WF/'predictions'/model/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit('b13_k1_first_FH',p,['score_pack','--phase','first'],gpu=15,cpu=160,needs=predictions,priority=60))
    tasks.append(submit('b13_k1_first_accept',p,['first'],cpu=32,needs=[need(WF/'score_packs/first/COMPLETE.json','COMPLETE_B13_K1_NATIVE_SCORE_PACK')],priority=55))
    tasks.append(submit('b13_k1_repeat_dispatch',p,['repeats'],cpu=8,needs=[need(WF/'REPEAT_SELECTION.json','FROZEN_B13_K1_DOSE_PER_FAMILY_BY_FULL_TUNE')],priority=55))
    tasks.append(submit('b13_k1_report_final',code/'b13_k1_report.py',[],cpu=32,needs=[need(BASE/'ACCEPTANCE.json','PASS_B13_K1_NATIVE_RL_COMPLETE_COMPARISON')],priority=55))
    atomic(ROOT/'resources/submissions/k1_native_main_graph.json',dict(time=stamp(),tasks=tasks,
        scope='K1 complete native RL/core controls after K9/K10 merged; 15 first plus10 repeat workflows; no E1'),True)
    print('K1_NATIVE_GRAPH_SUBMITTED',len(tasks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','real16_gate','score_pack','first','repeats','final','dispatch']);p.add_argument('--phase',choices=['first','repeats'],default='first');a=p.parse_args();globals()[a.action](a)
