"""Read-only fixed-cohort, component and frozen-main comparisons for each new route."""
from b19_common import *
import argparse

def main(branch):
    import numpy as np
    from b19_results_v1 import interval
    root=branch_root(branch);done=read(root/'acceptance/FULL_RESULTS_V1.json');cfg=read(done['config']['path'])
    feedback=read(cfg['feedback']);components=np.load(feedback['arrays']['components'],mmap_mode='r')
    fields=['NC','DAC','TTC','progress','DDC','history_comfort'];meta=read(NV/'resources/DATA.json');rows=[]
    for row in done['rows']:
        pop=row['population'];receipt=read(row['evidence']['path']);z=np.load(receipt['result']['path'])
        ids=z['indices'];choice=z['choice'];actual=z['selected_per_noise'];base=z['Base_per_noise']
        oldpath=W/f'1106-il_v2_k32_cross_benchmark_evaluation/workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/{pop}/COMPLETE.json'
        old=read(oldpath);previous=np.load(old['result']['path']);assert np.array_equal(ids,previous['indices'])
        original=previous['Base_per_noise'];oldrepair=previous['selected_per_noise'];delta=(actual-base).mean(1)
        fixed=original.mean(1);sessions=[meta['rows'][int(i)]['session'] for i in ids]
        groups=[]
        for label,mask in [('<70',fixed<70),('[70,90]',(fixed>=70)&(fixed<=90)),('>90',fixed>90)]:
            n=int(mask.sum());groups.append(dict(group=label,scenes=n,original_IL=float(original[mask].mean()) if n else None,
                own_base=float(base[mask].mean()) if n else None,own_repair=float(actual[mask].mean()) if n else None,
                own_repair_minus_own_base=float(delta[mask].mean()) if n else None,
                own_repair_gain_population_contribution=float(delta[mask].sum()/len(ids))))
        selected=components[ids,choice];unmodified=components[ids,0]
        assert selected.shape==unmodified.shape==(len(ids),5,6) and np.isfinite(selected).all()
        rows.append(dict(population=pop,scenes=len(ids),own_base_groups=row['groups'],original_IL_fixed_groups=groups,
            six_components={name:dict(own_base=float(unmodified[:,:,j].mean()),repair=float(selected[:,:,j].mean()),
                difference=float((selected[:,:,j]-unmodified[:,:,j]).mean())) for j,name in enumerate(fields)},
            zero_added_scene_noises=int(((base>0)&(actual==0)).sum()),zero_removed_scene_noises=int(((base==0)&(actual>0)).sum()),
            fraction_with_some_zero_noise_base=float((base==0).any(1).mean()),fraction_with_some_zero_noise_repair=float((actual==0).any(1).mean()),
            gain_given_weights_CI95=interval(delta,sessions),
            versus_frozen_original_repair=float((actual-oldrepair).mean()),
            versus_frozen_original_repair_CI95=interval((actual-oldrepair).mean(1),sessions),
            original_reference=ref(oldpath),own_reference=row['evidence']))
    save(root/'acceptance/OUTCOME_ANALYSIS_V1.json',dict(status='PASS_B19_S2_FIXED_COHORT_COMPONENT_AND_MAIN_COMPARISONS',branch=branch,
        source=ref(root/'acceptance/FULL_RESULTS_V1.json'),rows=rows,one_training_seed=True,
        session_interval_not_training_seed_uncertainty=True,components_are_six_actual_candidate_terms_not_predictions=True,
        no_new_training_inference_or_selection=True,time=stamp()))
    print('B19_S2_OUTCOMES_PASS',branch,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
