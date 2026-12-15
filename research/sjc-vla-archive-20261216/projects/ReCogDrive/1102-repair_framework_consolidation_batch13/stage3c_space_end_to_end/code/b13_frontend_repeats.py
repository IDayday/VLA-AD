"""Reviewed front-end training repeats; preserve first-wave evidence and frozen banks."""
from b13_common import *
from b13_frontend_fit import BASE
import argparse

REVIEW = BASE/'TRAINING_REPEAT_REVIEW.json'
PREPARED = BASE/'repeats/CONFIGURATIONS.json'


def prepare():
    check_code()
    review=read(REVIEW)
    assert review['status']=='REVIEWED_B13_FRONT_END_NECESSARY_TRAINING_REPEATS'
    assert read(BASE/'FIRST_WAVE_ACCEPTANCE.json')['status']=='PASS_B13_FRONT_END_FIRST_WAVE_FULL_COMPARISONS'
    configurations=[]
    for library in review['repeat_libraries']:
        assert library.startswith(('E2_','E3_','E4_'))
        first=read(ROOT/f'configs/frontend_end_to_end/{library}_S20261026.json')
        for seed in [20261027,20261028]:
            config=dict(first,seed=seed,name=f'FRONT_{library}_S{seed}')
            path=ROOT/f'configs/frontend_end_to_end/{library}_S{seed}.json'
            atomic(path,config,True)
            assert {k:v for k,v in config.items() if k not in ['seed','name']}=={k:v for k,v in first.items() if k not in ['seed','name']}
            configurations.append(str(path))
    atomic(PREPARED,dict(status='READY_B13_FRONT_END_REPEATED_TRAINING_CONFIGS',time=stamp(),configs=configurations,review=ref(REVIEW),only_training_seed_and_name_change=True),True)


def score_pack():
    check_code()
    configs=read(PREPARED)['configs']
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(devices)==16
    for path in configs:
        cfg=read(path)
        assert read(BASE/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434
    folder=BASE/'repeats/score_pack'
    folder.mkdir(parents=True,exist_ok=True)
    pending=list(configs);active=[];finished=[];failures=[];free=list(devices)
    while pending or active:
        while pending and free and not failures:
            path=pending.pop(0);device=free.pop(0);cfg=read(path)
            log=(folder/(cfg['name']+'.log')).open('x')
            child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',path],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT)
            active.append((child,log,cfg['name'],device))
        remaining=[]
        for child,log,name,device in active:
            rc=child.poll()
            if rc is None:
                remaining.append((child,log,name,device))
            else:
                log.close();free.append(device)
                (failures if rc else finished).append(dict(name=name,returncode=rc))
        active=remaining
        if failures and not active:
            raise RuntimeError(failures)
        atomic(folder/'LIVE.json',dict(time=stamp(),active=[r[2] for r in active],completed=len(finished),remaining=len(pending),failed=failures,one_training_process_per_GPU=True))
        if active:time.sleep(3)
    assert not failures
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_FRONT_END_REPEATED_SCORE_PACK',time=stamp(),models=finished,one_training_process_per_GPU=True),True)


def accept():
    check_code()
    import numpy as np
    source=read(BASE/'FIRST_WAVE_ACCEPTANCE.json');review=read(REVIEW)
    assert source['required_training_repeat_review_pending']
    configs=read(PREPARED)['configs'];manifest=read(BASE/'FEEDBACK_CASES.json')
    results={}
    for library in review['repeat_libraries']:
        original=read(BASE/'acceptance'/library/'COMPLETE.json')
        assert original['status']=='PASS_B13_FRONT_END_END_TO_END_LIBRARY'
        own=read(BASE/'feedback'/library/'merged/COMPLETE.json')
        raw=np.load(own['components_path'],mmap_mode='r')
        models=list(original['models'])
        for path in [p for p in configs if read(p)['library']==library]:
            cfg=read(path);name=cfg['name']
            run=BASE/'workflow/runs'/name/'formal'
            assert read(run/'COMPLETE.json')['status']=='COMPLETE_B13_CORE_COURSE'
            assert not read(run/'COMPLETE.json')['engineering_only']
            for epoch in range(1,5):
                done=read(run/f'epoch{epoch}/COMPLETE.json')
                assert done['calls']==3 and done['exposed']==32768 and not done['engineering_only']
                ranks=[read(run/f'epoch{epoch}/rank{r:02d}_FINAL.json') for r in range(16)]
                assert len({r['weights_sha256'] for r in ranks})==1
            folder=BASE/'workflow/scorers'/name/'formal';done=read(folder/'COMPLETE.json')
            assert not done['engineering_only']
            epoch=done['main_epoch']
            validation=[read(folder/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)]
            assert epoch==max(validation,key=lambda r:(r['PDMS'],-r['epoch']))['epoch']
            rows=[]
            for pop in ['TRAIN','TUNE','TEST']:
                receipt=folder/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json'
                d=read(receipt);z=np.load(d['result']['path'])
                ids=z['indices'];assert np.array_equal(ids,np.array(manifest['indices'][pop]))
                choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice'])
                selected=np.asarray(raw[ids,choice,:,0])*100
                base=np.asarray(raw[ids,0,:,0])*100
                oracle=np.asarray(raw[ids,...,0]).mean(2).max(1)*100
                assert np.max(abs(selected-z['selected_per_noise']))<1e-10 and abs(selected.mean()-d['PDMS'])<1e-10
                rows.append(dict(population=pop,scenes=len(ids),PDMS=float(selected.mean()),Base_PDMS=float(base.mean()),delta=float((selected-base).mean()),Oracle_PDMS=float(oracle.mean()),Oracle_gap=float(oracle.mean()-selected.mean()),source=ref(receipt)))
            models.append(dict(library=library,seed=cfg['seed'],selected_epoch=epoch,uses_TEST_for_selection=False,rows=rows,config=ref(path)))
        assert sorted(m['seed'] for m in models)==[20261026,20261027,20261028]
        results[library]=dict(models=models,source=ref(BASE/'acceptance'/library/'COMPLETE.json'))
    atomic(BASE/'repeats/ACCEPTANCE.json',dict(status='PASS_B13_FRONT_END_NECESSARY_TRAINING_REPEATS',time=stamp(),libraries=results,review=ref(REVIEW),all_full_TRAIN_TUNE_TEST=True,not_final_statistics=True),True)
    print('FRONT_END_NECESSARY_TRAINING_REPEATS_ACCEPTED',len(results),flush=True)


def dispatch():
    check_code();code=Path(__file__).parent;tasks=[];predictions=[]
    for path in read(PREPARED)['configs']:
        cfg=read(path);name=cfg['name'];ident='b13_r078_front_repeat_'+name
        ready=[need(PREPARED,'READY_B13_FRONT_END_REPEATED_TRAINING_CONFIGS'),need(REVIEW,'REVIEWED_B13_FRONT_END_NECESSARY_TRAINING_REPEATS')]
        tasks.append(submit(ident+'_A',code/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,needs=ready,priority=48))
        tasks.append(submit(ident+'_prediction',code/'b13_v1_prediction.py',['pool','--config',path,'--world',16],gpu=16,cpu=80,needs=[need(BASE/'workflow/runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=49))
        predictions.append(need(BASE/'workflow/predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit('b13_r078_front_repeat_FH_pack',code/'b13_frontend_repeats.py',['score_pack'],gpu=16,cpu=96,needs=predictions,priority=50))
    tasks.append(submit('b13_r078_front_repeat_acceptance',code/'b13_frontend_repeats.py',['accept'],cpu=24,needs=[need(BASE/'repeats/score_pack/COMPLETE.json','COMPLETE_B13_FRONT_END_REPEATED_SCORE_PACK')],priority=40))
    tasks.append(submit('b13_r078_front_final_statistics',code/'b13_frontend_repeats.py',['finalize'],cpu=24,needs=[need(BASE/'repeats/ACCEPTANCE.json','PASS_B13_FRONT_END_NECESSARY_TRAINING_REPEATS')],priority=40))
    atomic(ROOT/'resources/submissions/r078_front_repeats.json',dict(time=stamp(),tasks=tasks,review=ref(REVIEW),scope='Necessary training repeats only; unchanged bank, teacher, budget, initialization and complete evaluation'),True)
    print('FRONT_REPEAT_TASKS_SUBMITTED',len(tasks),flush=True)


def finalize():
    check_code()
    import numpy as np
    from b13_frontend_statistics import selected_vector
    first=read(BASE/'FIRST_WAVE_ACCEPTANCE.json');repeat=read(BASE/'repeats/ACCEPTANCE.json')
    review=read(REVIEW);specs=read(BASE/'LIBRARIES.json')['libraries'];meta=read(NV/'resources/DATA.json')
    assert repeat['status']=='PASS_B13_FRONT_END_NECESSARY_TRAINING_REPEATS'
    all_libraries={};vectors={};bands=[];sources=[]
    for spec in specs:
        name=spec['name'];original=read(BASE/'acceptance'/name/'COMPLETE.json')
        models=repeat['libraries'][name]['models'] if name in repeat['libraries'] else original['models']
        expected=[20261026,20261027,20261028] if name in review['repeat_libraries'] or spec['group'] in ['E1','R6'] else [20261026]
        assert sorted(m['seed'] for m in models)==expected
        vectors[name]={};statistics={}
        for pop in ['TRAIN','TUNE','TEST']:
            scores=[];oracles=[];vectors[name][pop]={}
            for model in models:
                ids,selected,base,proof=selected_vector(model['config']['path'],pop)
                assert np.array_equal(ids,np.array(meta['indices'][pop]))
                row=next(r for r in model['rows'] if r['population']==pop)
                assert abs(selected.mean()-row['PDMS'])<1e-10
                scores.append(float(selected.mean()));oracles.append(row['Oracle_PDMS'])
                vectors[name][pop][model['seed']]=selected;sources.append(proof)
                delta=selected-base
                for label,mask in [('Base_lt70',base<70),('Base_70to90',(base>=70)&(base<=90)),('Base_gt90',base>90)]:
                    hurt=delta[mask]<-1e-8
                    bands.append(dict(library=name,seed=model['seed'],population=pop,group=label,scenes=int(mask.sum()),delta=float(delta[mask].mean()) if mask.any() else 0.,overall_contribution=float(delta[mask].sum()/len(delta)),harm_fraction=float(hurt.mean()) if mask.any() else 0.,mean_loss_on_harmed=float(-delta[mask][hurt].mean()) if hurt.any() else 0.))
            assert max(oracles)-min(oracles)<1e-10
            statistics[pop]=dict(mean=float(np.mean(scores)),training_seeds=len(scores),training_seed_SD=float(np.std(scores,ddof=1)) if len(scores)>1 else None,Oracle_PDMS=oracles[0],Oracle_gap=float(oracles[0]-np.mean(scores)),ordinary_delta=float(np.mean(scores)-base.mean()))
        all_libraries[name]=dict(library=spec,statistics=statistics,models=models,source=ref(BASE/'acceptance'/name/'COMPLETE.json'))
    construction_groups={}
    for group in ['E2_RANDOM_GROUPS','E3_SHUFFLED_PAIRS','E4_RANDOM_D48']:
        names=[s['name'] for s in specs if s['group']==group]
        construction_groups[group]={}
        for pop in ['TRAIN','TUNE','TEST']:
            means=[all_libraries[n]['statistics'][pop]['mean'] for n in names]
            construction_groups[group][pop]=dict(mean_of_library_training_means=float(np.mean(means)),construction_seeds=len(names),construction_seed_SD_of_training_means=float(np.std(means,ddof=1)),within_library_training_SD=[all_libraries[n]['statistics'][pop]['training_seed_SD'] for n in names],values=means,not_nine_independent_construction_draws=True)
    contrasts=[]
    for pop in ['TUNE','TEST']:
        ids=np.array(meta['indices'][pop]);sessions=np.array([meta['rows'][int(i)]['session'] for i in ids])
        unique,inverse=np.unique(sessions,return_inverse=True);counts=np.bincount(inverse)
        boot=np.random.default_rng(2026111378).multinomial(len(unique),np.full(len(unique),1/len(unique)),4000);denom=boot@counts
        def mean_policy(name):return np.mean(list(vectors[name][pop].values()),axis=0)
        def compare(left_name,right_name,left,right,scope):
            delta=left-right;dist=(boot@np.bincount(inverse,weights=delta))/denom
            contrasts.append(dict(population=pop,reference=left_name,other=right_name,ordinary_PDMS_difference=float(delta.mean()),descriptive_session_bootstrap95CI=np.quantile(dist,[.025,.975]).tolist(),sessions=len(unique),scope=scope,averages_of_separate_policies_not_deployment_ensembles=True,not_training_seed_confidence=True,no_multiple_testing_correction=True))
        for group,reference in [('E2_RANDOM_GROUPS','E1_DIRECTION_MATCHED'),('E3_SHUFFLED_PAIRS','E1_DIRECTION_MATCHED'),('E4_RANDOM_D48','R6_FIXED_NATIVE_CLUSTERS')]:
            names=[s['name'] for s in specs if s['group']==group]
            compare(reference,group,mean_policy(reference),np.mean([mean_policy(n) for n in names],axis=0),'structured reference training mean versus equal-weight construction means; no best random bank selection')
            for name in names:compare(reference,name,mean_policy(reference),mean_policy(name),'individual random bank training mean; all declared construction seeds retained')
        native=[]
        for seed in [20261026,20261027,20261028]:
            _,selected,_,proof=selected_vector(ROOT/f'configs/strength/L15_S{seed}.json',pop);native.append(selected);sources.append(proof)
        compare('native_main_mixed_operator_bank','R6_FIXED_NATIVE_CLUSTERS',np.mean(native,axis=0),mean_policy('R6_FIXED_NATIVE_CLUSTERS'),'only native conditional candidates3/7 replaced; all three training seeds averaged separately')
    atomic(BASE/'FINAL_ACCEPTANCE.json',dict(status='PASS_B13_FRONT_END_REQUIRED_END_TO_END_CONTROLS',time=stamp(),libraries=all_libraries,construction_groups=construction_groups,contrasts=contrasts,bands=bands,sources=sources,first_wave=ref(BASE/'FIRST_WAVE_ACCEPTANCE.json'),repeat_review=ref(REVIEW),repeat_acceptance=ref(BASE/'repeats/ACCEPTANCE.json'),necessary_training_repeats_reviewed=True,all_required_repeats_complete=True,all_full_TRAIN_TUNE_TEST=True,training_and_construction_randomness_separate=True,not_new_main_model_selection=True),True)
    print('FRONT_END_REQUIRED_CONTROLS_FINALLY_ACCEPTED',len(all_libraries),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','score_pack','accept','dispatch','finalize'])
    globals()[p.parse_args().action]()
