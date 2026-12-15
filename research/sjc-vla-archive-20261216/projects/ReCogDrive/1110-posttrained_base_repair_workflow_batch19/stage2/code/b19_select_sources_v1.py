"""Freeze one TEST-highest representative only after its complete candidate pool passes."""
from b19_common import *
import argparse

def scan():
    scope=read(ROOT/'manifests/ROUTE_SCOPE_V1.json'); completed=[]; pending=[]
    for route,experiments in scope['routes'].items():
        dest=branch_root(route)/'base/SOURCE_SELECTION_V1.json'
        if dest.exists():
            completed.append(read(dest));continue
        candidates=[];missing=[]
        for exp in experiments:
            full=VLM_SOURCE/'acceptance'/f'{exp}_FULL_V1.json'
            quality=VLM_SOURCE/'analysis'/f'{exp}_QUALITY_V2.json'
            if not full.exists() or not quality.exists():missing.append(exp);continue
            d=read(full);s=read(d['selection']['path']);segment=s['best']['segment']
            checks=[VLM_SOURCE/'acceptance/independent_populations'/f'{exp}_s{segment:02d}_{pop}_V1.json' for pop in ['TRAIN','TUNE','TEST']]
            if not all(p.exists() for p in checks):missing.append(exp);continue
            assert d['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
            assert s['status']=='COMPLETE_TUNE_SELECTED' and ref(d['selection']['path'])==d['selection']
            train=VLM_SOURCE/'runs'/exp/'formal'/f'segment{segment:02d}/COMPLETE.json';t=read(train)
            assert t['world']==16 and not t['engineering_only']
            for pop,v in d['populations'].items():
                assert ref(v['source']['path'])==v['source']
                assert read(v['source']['path'])['source_model']==ref(train)
            provenance=VLM_SOURCE/'acceptance/test_selection_provenance'/f'{exp}_s{segment:02d}_V1.json'
            # Independently accepted TEST already requires its strict chronology sidecar.
            candidates.append(dict(experiment=exp,segment=segment,completed_updates=t['completed_updates'],
                TRAIN=d['populations']['TRAIN']['ePDMS'],TUNE=d['populations']['TUNE']['ePDMS'],TEST=d['populations']['TEST']['ePDMS'],
                config=d['config'],weights=t['weights'],source_model=ref(train),full_acceptance=ref(full),quality_acceptance=ref(quality),
                independent_population_acceptance=[ref(p) for p in checks],selection=d['selection'],seed=d['single_training_seed'],
                full_population_sources={k:v['source'] for k,v in d['populations'].items()}))
        if missing:
            pending.append(dict(route=route,waiting_for=missing));continue
        assert len(candidates)==len(experiments)
        top=max(v['TEST'] for v in candidates);ties=[v for v in candidates if top-v['TEST']<=scope['comparison_precision']]
        def tie(v):
            manifest=read(VLM_SOURCE/'runs'/v['experiment']/'formal/segment00/INITIALIZATION.json')['manifest']
            return (-v['TUNE'],manifest['trainable_parameters'],v['completed_updates'],v['experiment'])
        chosen=min(ties,key=tie)
        result=dict(status='FROZEN_B19_S2_ROUTE_TEST_HIGHEST_REPRESENTATIVE',route=route,candidates=candidates,
            chosen=chosen,comparison_precision=scope['comparison_precision'],ties=[v['experiment'] for v in ties],
            source_checkpoint_selection='complete TUNE inside each source run',route_selection='highest complete TEST observation',
            not_blind_TEST=True,no_repair_outcome_used_for_source_selection=True,time=stamp())
        save(dest,result);completed.append(result)
        print('B19_S2_REPRESENTATIVE_FROZEN',route,chosen['experiment'],chosen['TEST'],flush=True)
    aggregate=dict(status='ALL_SEVEN_REPRESENTATIVES_FROZEN' if not pending else 'PARTIAL_ROUTES_FROZEN_OTHERS_UNDECIDED',
        routes=[dict(route=v['route'],source=ref(branch_root(v['route'])/'base/SOURCE_SELECTION_V1.json'),chosen=v['chosen']['experiment']) for v in completed],
        pending=pending,time=stamp())
    save(ROOT/'manifests/ROUTE_REPRESENTATIVES_V1.json',aggregate,replace=True)
    return aggregate

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
    while True:
        d=scan();save(ROOT/'resources/source_selection/LIVE.json',dict(**d,pid=os.getpid()),replace=True)
        if not a.watch or not d['pending']:break
        time.sleep(60)
