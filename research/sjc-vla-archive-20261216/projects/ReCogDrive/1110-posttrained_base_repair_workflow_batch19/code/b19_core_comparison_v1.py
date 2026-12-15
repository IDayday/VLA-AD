"""Same-TEST paired comparison with the frozen historical main; no weight selection."""
from b19_common import *

def build(branch,accepted):
    import numpy as np
    from b19_results_v1 import interval
    root=branch_root(branch);destination=root/'acceptance/FROZEN_CORE_COMPARISON_V1.json'
    if destination.exists():return read(destination)
    oldpath=W/'1106-il_v2_k32_cross_benchmark_evaluation/workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/TEST/COMPLETE.json'
    old=read(oldpath);assert abs(old['ePDMS']-91.03649903172263)<1e-9
    new=next(r for r in accepted['rows'] if r['population']=='TEST');d=read(new['evidence']['path'])
    oldpack=np.load(old['result']['path']);newpack=np.load(d['result']['path'])
    ids=newpack['indices'];assert np.array_equal(oldpack['indices'],ids)
    original_base=oldpack['Base_per_noise'].mean(1);old_selected=oldpack['selected_per_noise'].mean(1)
    own_base=newpack['Base_per_noise'].mean(1);own_selected=newpack['selected_per_noise'].mean(1)
    diff=own_selected-old_selected;native_gain=own_base-original_base;old_gain=old_selected-original_base
    assert abs(diff.mean()-new['relative_to_frozen_main_TEST'])<1e-9
    meta=read(NV/'resources/DATA.json');sessions=[meta['rows'][int(i)]['session'] for i in ids]
    native_positive=native_gain>1e-8;both=native_positive&(old_gain>1e-8)
    result=dict(status='COMPLETE_B19_PAIRED_FROZEN_MAIN_COMPARISON',branch=branch,scenes=len(ids),
        difference_to_frozen_main=float(diff.mean()),difference_CI95_given_weights=interval(diff,sessions),
        native_positive_scenes=int(native_positive.sum()),also_positive_under_original_repair=int(both.sum()),
        positive_scene_overlap_fraction=float(both.sum()/native_positive.sum()) if native_positive.any() else None,
        native_gain_original_repair_gain_correlation=float(np.corrcoef(native_gain,old_gain)[0,1]),
        source_original=ref(oldpath),source_new=new['evidence'],fixed_model_comparison_not_new_training=True,
        no_training_seed_uncertainty=True,no_claim_of_same_trajectory_or_causal_mechanism_from_overlap=True)
    save(destination,result);return result
