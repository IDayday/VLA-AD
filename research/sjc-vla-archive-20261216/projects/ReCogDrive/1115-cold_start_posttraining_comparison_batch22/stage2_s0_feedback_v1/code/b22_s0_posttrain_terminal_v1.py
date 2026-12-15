"""Reuse exact accepted terminal weights or queue only missing S0COST TEST."""
from b21_common_v1 import *
from b22_s0_submit_v2 import submit

def main():
    import numpy as np
    parent=ROOT.parent;meta=read(parent/'manifests/DATA_V2.json')
    for group in ['B22-SFT-NAT','B22-SFT-BAL','B22-GRPO-NAT','B22-GRPO-BAL']:
        selection=ROOT/'posttraining_S0COST'/group/'SELECTION_V1.json';d=read(selection)
        dest=selection.parent/'TERMINAL_V1.json'
        if dest.exists():continue
        r=d['selected'];weights=r.get('weights');reused=None
        if not weights:
            save(dest,dict(status='REUSED_PUBLIC_E0_NO_NEW_TEST',time=stamp(),selection=ref(selection),
                public_Base=ref(parent/'manifests/COMMON_IL_BASE_REFERENCE_V1.json')));continue
        name='FINAL_'+weights['sha256'][:12]+'_TEST'
        prior=parent/'evaluation'/group/name/'official_v2/COMPLETE.json'
        if prior.exists():
            v=read(prior);assert v['weights']==weights and v['population']=='TEST' and v['scenes']==12146
            scores=np.load(v['scores']['path']);assert scores['scores'].shape==(12146,5)
            assert np.array_equal(scores['indices'],meta['indices']['TEST'])
            assert np.isfinite(scores['scores']).all() and abs(float(scores['scores'].mean())-v['mean_ePDMS'])<1e-9
            save(dest,dict(status='REUSED_EXACT_WEIGHT_AND_ACCEPTED_FULL_TEST',time=stamp(),selection=ref(selection),
                weights=weights,source=ref(prior),ePDMS=v['mean_ePDMS'],no_new_inference=True,
                historical_result_not_new_blind_test=True))
            print('B22_S0COST_TEST_REUSED',group,v['mean_ePDMS'],flush=True);continue
        name='S0COST_'+weights['sha256'][:12]+'_TEST'
        spec=ROOT/'configs/posttraining_S0COST'/group/(name+'.json')
        if not spec.exists():save(spec,dict(population='TEST',indices=meta['indices']['TEST'],weights=weights,
            update=r['update'],roles=['S0COST_selected'],frozen_selection=ref(selection),no_TEST_control_of_model_selection=True))
        slug=group.lower().replace('-','_').removeprefix('b22_')
        extra=[selection,spec,ROOT/'BUDGET_REFERENCE_S0_V1.json',ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json']
        extra += [parent/'code'/n for n in ['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_v2_cpu_v1.py']]
        infer=submit('b22_s0_'+slug+'_TEST_predictions_v1',
            ['{python}','-u','-B',ROOT/'code/b22_s0_posttrain_evaluate_v1.py','pool','--group',group,
             '--name',name,'--spec',spec,'--processes','4','--cache-scope','TEST_v2'],
             cpus=128,mem=256,priority=-66,exclusive=True,extra_files=extra)
        score=submit('b22_s0_'+slug+'_TEST_official_scores_v1',
            ['{python}','-u','-B',ROOT/'code/b22_s0_posttrain_score_v1.py','--group',group,'--name',name,'--workers','13'],
             deps=[infer],gpus=0,cpus=14,mem=96,priority=-67,extra_files=extra)
        save(dest,dict(status='MISSING_EXACT_TEST_SUBMITTED',time=stamp(),selection=ref(selection),
            weights=weights,inference=infer,scoring=score,
            expected_result=str(ROOT/'evaluation'/group/name/'official_v2/COMPLETE.json'),
            no_additional_TRAIN_requested_for_posttraining_S0COST=True))

if __name__=='__main__':main()
