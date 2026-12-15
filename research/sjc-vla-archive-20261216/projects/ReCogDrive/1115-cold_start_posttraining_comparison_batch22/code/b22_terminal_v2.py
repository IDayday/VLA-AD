"""Only frozen TUNE-selected representatives may enter native TRAIN/TEST evaluation."""
from b22_common_v1 import *

def main(group,submit,event):
    frozen=ROOT/'selection'/group/'FINAL_SELECTION_V1.json'
    if not frozen.exists():return
    selection=read(frozen);assert selection['status']=='FROZEN_B22_BUDGET_AND_SUFFICIENT_REPRESENTATIVES'
    assert selection['all_prescribed_full_TUNE_accepted'] and not selection['TEST_used_for_selection']
    models={}
    for role in ['budget_selected','budget_best_updated','sufficient_selected','sufficient_best_updated']:
        row=selection[role]
        if row.get('weights'):
            sha256=row['weights']['sha256'];models.setdefault(sha256,dict(weights=row['weights'],update=row['update'],roles=[]))['roles'].append(role)
    if not models:return
    slug=group.lower().replace('-','_');cache_id=slug+'_TEST_raw_conditions_v2'
    files=[ROOT/'code'/n for n in ['b22_test_cache_v2.py','b22_common_v1.py','b22_original_v3.py']]+[frozen,
        ROOT/'manifests/ORIGINAL_MODELS_V1.json',ROOT/'manifests/DATA_V2.json',ROOT/'acceptance/COLD_CONCURRENCY_DSW_V1.json']
    submit(cache_id,16,160,512,15,[],['{python}','-u','-B',ROOT/'code/b22_test_cache_v2.py','pool','--group',group,'--scope','TEST_v2'],files)
    for fingerprint,row in models.items():
        for pop in ['TRAIN','TEST']:
            name='FINAL_'+fingerprint[:12]+'_'+pop;spec=ROOT/'configs/evaluation'/group/(name+'.json')
            if not spec.exists():save(spec,dict(population=pop,indices=read(ROOT/'manifests/DATA_V2.json')['indices'][pop],
                weights=row['weights'],update=row['update'],roles=row['roles'],frozen_selection=ref(frozen),
                no_TEST_control_of_model_selection=True))
            infer=slug+'_'+pop+'_terminal_'+fingerprint[:12]+'_predictions_v1';score=slug+'_'+pop+'_terminal_'+fingerprint[:12]+'_scores_v2'
            files=[ROOT/'code'/n for n in ['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_v2_cpu_v1.py','b22_evaluate_v1.py','b22_score_v3.py']]
            files += [spec,frozen,ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json']
            deps=[cache_id] if pop=='TEST' else []
            submit(infer,16,160,256,25,deps,['{python}','-u','-B',ROOT/'code/b22_evaluate_v1.py','pool','--group',group,
                '--name',name,'--spec',spec,'--processes','4','--cache-scope','TEST_v2' if pop=='TEST' else 'formal'],files)
            submit(score,0,14,96,25,[infer],['{python}','-u','-B',ROOT/'code/b22_score_v3.py','--group',group,'--name',name,'--workers','13'],files)
