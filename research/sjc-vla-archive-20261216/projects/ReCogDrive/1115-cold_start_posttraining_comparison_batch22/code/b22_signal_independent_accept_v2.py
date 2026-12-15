"""Interpret the actual16 per-scene gradient probe without calling it a DDP update."""
from b22_common_v1 import *
import math,statistics

def main():
    source=ROOT/'acceptance/SIGNAL_REAL16_V1.json';d=read(source);rows=d['rows']
    assert d['status']=='PASS_B22_REAL16_POLICY_REFERENCE_GRADIENTS_SEPARATE' and len(rows)==d['actual_devices']==16
    assert d['optimizer_updates']==0 and d['not_a_replacement_for_DDP_update_gate']
    assert len({r['physical_device'] for r in rows})==16 and {r['rank'] for r in rows}==set(range(16))
    for r in rows:
        assert r['updates']==0 and r['frozen_reference_unchanged'] and r['engineering_only']
        assert all(math.isfinite(r[k]) and r[k]>=0 for k in ['policy_parameter_gradient_norm','reference_parameter_gradient_norm'])
        if r['details']['zero_variance_group_fraction']==1:assert r['policy_parameter_gradient_norm']==0
    beta=read(ROOT/'configs/B22-GRPO-NAT/LR1_R8.json')['reference_BC_coefficient']
    policy=[r['policy_parameter_gradient_norm'] for r in rows];reference=[r['reference_parameter_gradient_norm'] for r in rows]
    zero=[r['rank'] for r in rows if r['details']['zero_variance_group_fraction']==1]
    out=ROOT/'acceptance/SIGNAL_REAL16_INDEPENDENT_V1.json'
    save(out,dict(status='PASS_INDEPENDENT_INITIAL_IL_PARAMETER_BRANCH_PROBE_INTERPRETATION',time=stamp(),
        source=ref(source),probe_model='original public IL before production updates',individual_scenes=16,
        policy_parameter_gradient_nonzero_scenes=sum(v>0 for v in policy),reference_parameter_gradient_nonzero_scenes=sum(v>0 for v in reference),
        zero_reward_variance_ranks=zero,policy_norm_mean=statistics.mean(policy),unweighted_reference_norm_mean=statistics.mean(reference),
        actual_reference_BC_coefficient=beta,coefficient_weighted_reference_norm_mean=beta*statistics.mean(reference),
        no_DDP_average_or_optimizer_step_in_this_probe=True,not_production_update_fraction=True,
        not_a_quality_improvement_claim=True,production_still_uses_reward_SD_and_hook_statistics_and_TUNE=True))
    print('PARAMETER_BRANCH_PROBE_INDEPENDENT_INTERPRETATION_PASS',flush=True)
if __name__=='__main__':main()
