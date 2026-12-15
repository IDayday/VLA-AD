"""Independent population/selection checks and separately attributed queue costs."""
from pathlib import Path
import json,datetime,hashlib,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;POOL=Path('/mnt/workspace/compute-pool/pools/main')
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main():
    graph=read(ROOT/'resources/TASK_GRAPH_V1.json');models=[];costs=[];counts=dict(TRAIN=85813,TUNE=17475,TEST=12146)
    for ident in graph['tasks']:
        result=read(POOL/'results'/(ident+'.json'));assert result['status']=='COMPLETE'
        start=read(POOL/'claims'/ident/'STARTED.json');spec=read(POOL/'tasks'/(ident+'.json'))
        seconds=(datetime.datetime.fromisoformat(result['time'])-datetime.datetime.fromisoformat(start['time'])).total_seconds();assert seconds>=0
        costs.append(dict(task=ident,node=result['node'],seconds=seconds,gpus=spec['resources']['gpus'],reserved_cpus=spec['resources']['cpus'],
            allocated_GPU_hours=spec['resources']['gpus']*seconds/3600,reserved_CPU_hours=spec['resources']['cpus']*seconds/3600,
            engineering_only=any(x in ident for x in ['real16','_accept_']),spec=ref(POOL/'tasks'/(ident+'.json')),start=ref(POOL/'claims'/ident/'STARTED.json'),end=ref(POOL/'results'/(ident+'.json'))))
    for m in graph['models']:
        cfg=read(m['config']);p=B16/'accepted'/(cfg['name']+'.json');d=read(p)
        assert d['status']=='PASS_B16_FULL_ORDINARY_SELECTED_POLICY' and d['model_chosen_by_full_TUNE']
        assert d['K']==32 and d['dose']==1 and d['seed']==20261027
        lib=read(m['library']);bank=np.load(lib['artifact']['path']);pair=read(lib['pairs']['path']);rp=np.load(pair['artifact']['path'])
        assert len(rp['base'])==2386 and np.max(abs(bank['basis'].T@bank['basis']-np.eye(48)))<1e-8
        expected=np.random.default_rng(m['construction_seed']).integers(0,32,size=2386,dtype=np.int64)
        assert np.array_equal(bank['labels'],expected)
        assert np.array_equal(np.bincount(expected,minlength=32),np.array(lib['counts']))
        assert sum(lib['counts'])==2386 and lib['correct_same_scene_GT_pairs_preserved']
        assert lib['formal_D48_basis_exactly_reused'] and not bank['delta'][0].any()
        assert np.max(np.sqrt(np.square(bank['delta'].astype(float)).mean(1)))<=2*lib['D0']+1e-7
        rows=[]
        for pop,n in counts.items():
            metric=d['population_metrics'][pop];proof=read(metric['source']['path']);z=np.load(proof['result']['path'])
            assert proof['scenes']==n and z['selected_per_noise'].shape==(n,5)
            assert np.array_equal(z['choice'],z['scores'].argmax(1))
            assert abs(z['selected_per_noise'].mean()-metric['ePDMS'])<1e-9
            assert abs(z['Base_per_noise'].mean()-metric['Base_ePDMS'])<1e-9
            oracle=next(r for r in d['Oracle'] if r['population']==pop)
            assert oracle['scenes']==n and oracle['fixed_scene_choice_S0_S4']
            assert oracle['Oracle_ePDMS']+1e-8>=metric['ePDMS']
            rows.append(dict(population=pop,scenes=n,Base_ePDMS=metric['Base_ePDMS'],ordinary_ePDMS=metric['ePDMS'],
                gain=metric['delta'],Oracle_ePDMS=oracle['Oracle_ePDMS'],full_TUNE_selected_epoch=d['epoch'],
                ordinary_evidence=metric['source'],oracle_evidence=oracle['result']))
        reports=[]
        for q in (ROOT/'workflow/cost_reports'/cfg['name']).glob('*.json'):
            v=read(q);assert v['status']=='PASS_MEASURED_UNMODIFIED_KERNEL';reports.append(v)
        assert len([v for v in reports if v['scope']=='formal' and v['kernel'].endswith('b13_v1_train.py')])==16
        assert len([v for v in reports if v['scope']=='formal' and v['kernel'].endswith('score_ddp.py')])==16
        own=[x for x in costs if x['task'].startswith(m['prefix']+'_')]
        prefix=[]
        for task,part,epoch in [(m['A3_formal_task'],'runs',4),(m['F_formal_task'],'scorers',d['epoch'])]:
            v=next(x for x in costs if x['task']==task);endpath=Path(cfg['workflow_root'])/part/cfg['name']/'formal'/f'epoch{epoch}'/('evaluation/TUNE/COMPLETE.json' if part=='scorers' and epoch==0 else 'COMPLETE.json');end=read(endpath)
            start=read(v['start']['path']);duration=(datetime.datetime.fromisoformat(end['time'])-datetime.datetime.fromisoformat(start['time'])).total_seconds();assert 0<duration<=v['seconds']+1
            prefix.append(dict(task=task,selected_epoch=epoch,allocated_prefix_GPU_hours=16*duration/3600,
                definition='task allocation start through selected-epoch training completion; includes initialization and earlier inline validation'))
        models.append(dict(construction_seed=m['construction_seed'],training_seed=20261027,config=ref(m['config']),library=ref(m['library']),acceptance=ref(p),
            rows=rows,TEST_delta_vs_formal_main=d['main_TEST_delta'],TEST_session_paired_CI95=d['TEST_session_paired_95pct'],
            full_rebuild_allocated_GPU_hours=sum(x['allocated_GPU_hours'] for x in own),
            A3_and_F_full_training_tasks_GPU_hours=sum(x['allocated_GPU_hours'] for x in own if x['task'] in [m['A3_formal_task'],m['F_formal_task']]),
            source_selected_training_prefix=prefix,rank_cost_reports=reports,
            all_formal_GPU_device_names=sorted({v['accelerator']['device_name'] for v in reports if v['scope']=='formal'}),
            summed_process_CPU_seconds=sum(v['process_CPU_seconds'] for v in reports),
            peak_allocated_GiB=max(v['accelerator'].get('peak_allocated_GiB',0) for v in reports if v['scope']=='formal')))
    tests=[next(r['ordinary_ePDMS'] for r in m['rows'] if r['population']=='TEST') for m in models]
    worst=min(models,key=lambda m:(next(r['ordinary_ePDMS'] for r in m['rows'] if r['population']=='TEST'),m['construction_seed']))
    result=dict(status='PASS_THREE_RANDOM_GROUP_FREE_END_TO_END_POPULATIONS_AND_COSTS',time=stamp(),models=models,queue_cost_rows=costs,
        TEST_mean=float(np.mean(tests)),TEST_min=float(min(tests)),TEST_max=float(max(tests)),
        construction_repeats=3,single_training_seed=20261027,construction_spread_not_training_seed_variance=True,
        baseline=ref(B16/'resources/NEW_BASELINE.json'),no_training_epoch_selected_by_TEST=True,display_library_selected_by_lowest_TEST=True,worst_display_construction_seed=worst['construction_seed'],all_displayed_metrics_use_same_worst_bank=True,selected_extreme_is_not_an_unbiased_random_method_estimate=True,
        original_construction_CPU_seconds_not_captured=False,construction_cost=ref(ROOT/'resources/CONSTRUCTION_COST_V1.json'),DSW_smoke_and_shared_input_original_costs_not_in_queue_card_hours=True,
        no_filler_in_scientific_cost_rows=True)
    write(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json',result)
    write(ROOT/'acceptance/FULL_WORKFLOW_COMPLETE_V1.json',dict(status='PASS_B16_RANDOM_GROUP_FREE_COMPLETE_WORKFLOW',time=stamp(),analysis=ref(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json'),
        models=3,all_90_public_tasks_complete=True,full_TRAIN_TUNE_TEST=True,individual_seed_results_retained=True,official_mixed_EC_recomputed_by_independent_model_acceptance=True))
    print('B16_RANDOM_GROUP_FREE_NUMERIC_COMPLETE',tests,flush=True)
if __name__=='__main__':main()
