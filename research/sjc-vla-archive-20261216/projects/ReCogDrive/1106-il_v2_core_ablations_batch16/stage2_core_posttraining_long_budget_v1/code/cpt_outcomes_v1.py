"""Final ordinary model: fixed original-IL cohorts, components and session intervals."""
from cpt_common_v1 import *
import argparse


def interval(delta,sessions):
    import numpy as np
    names=sorted(set(sessions))
    sums=np.asarray([delta[np.asarray(sessions)==name].sum() for name in names])
    counts=np.asarray([sessions.count(name) for name in names])
    rng=np.random.default_rng(20261113)
    samples=rng.integers(len(names),size=(10000,len(names)))
    return np.percentile(sums[samples].sum(1)/counts[samples].sum(1),[2.5,97.5]).tolist()


def run(exp):
    import numpy as np
    import pandas as pd
    chosen=read(ROOT/'analysis'/exp/'SELECTED_V1.json')
    assert chosen['status']=='FROZEN_CPT_TUNE_SELECTED_COMPLETE_COURSE_REPRESENTATIVE'
    update=chosen['chosen']['update']
    meta=read(NV/'resources/DATA.json')
    rows=[]
    for pop,count in [('TRAIN',85813),('TUNE',17475),('TEST',12146)]:
        proof_path=ROOT/'evaluation'/exp/f'U{update:08d}'/pop/'COMPLETE.json'
        proof=read(proof_path)
        assert proof['scenes']==count and proof['full_population'] and proof['exact_actual_policy_joint_EC']
        actual=np.load(proof['result']['path'])
        oldpath=W/f'1106-il_v2_k32_cross_benchmark_evaluation/workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/{pop}/COMPLETE.json'
        reference=read(oldpath)
        with np.load(reference['result']['path']) as previous:
            ids=previous['indices'].copy()
            base=previous['Base_per_noise'].copy()
            repair=previous['selected_per_noise'].copy()
        assert np.array_equal(ids,sorted(meta['indices'][pop]))
        assert actual.shape==base.shape==repair.shape==(count,5)
        sessions=[meta['rows'][int(i)]['session'] for i in ids]
        base_mean=base.mean(1)
        delta=(actual-base).mean(1)
        groups=[]
        for name,mask in [('<70',base_mean<70),('[70,90]',(base_mean>=70)&(base_mean<=90)),('>90',base_mean>90)]:
            n=int(mask.sum())
            groups.append(dict(group=name,scenes=n,original_IL=float(base[mask].mean()) if n else None,
                 posttrained=float(actual[mask].mean()) if n else None,delta=float(delta[mask].mean()) if n else None,
                 whole_population_contribution=float(delta[mask].sum()/count)))
        components={}
        fields=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance',
                'traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort','two_frame_extended_comfort']
        frames=[pd.read_csv(v['path']) for v in proof['CSVs']]
        for field in fields:
            values=np.concatenate([f[field].to_numpy() for f in frames])
            components[field]=dict(mean_on_valid=float(np.nanmean(values)) if np.isfinite(values).any() else None,
                                   valid_scene_noises=int(np.isfinite(values).sum()),missing_scene_noises=int((~np.isfinite(values)).sum()))
        rows.append(dict(population=pop,scenes=count,ePDMS=float(actual.mean()),original_IL=float(base.mean()),
             gain=float(delta.mean()),gain_CI95=interval(delta,sessions),formal_repair=float(repair.mean()),
             versus_formal_repair=float((actual-repair).mean()),versus_formal_repair_CI95=interval((actual-repair).mean(1),sessions),
             original_IL_fixed_groups=groups,actual_components=components,per_noise=actual.mean(0).tolist(),
             zero_added_scene_noises=int(((base>0)&(actual==0)).sum()),zero_removed_scene_noises=int(((base==0)&(actual>0)).sum()),
             result=ref(proof_path),original_reference=ref(oldpath)))
    save(ROOT/'analysis'/exp/'OUTCOMES_V1.json',dict(status='PASS_CPT_FULL_ORDINARY_RESULTS_COHORTS_AND_FIXED_COMPARISONS',time=stamp(),
         experiment=exp,selection=ref(ROOT/'analysis'/exp/'SELECTED_V1.json'),rows=rows,
         one_training_seed=True,five_action_noises_not_five_training_seeds=True,
         intervals_conditional_on_fixed_weights_not_seed_variation=True,ordinary_single_native_model=True))
    print('CPT_FULL_ORDINARY_OUTCOMES_PASS',exp,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',required=True)
    run(p.parse_args().experiment)
