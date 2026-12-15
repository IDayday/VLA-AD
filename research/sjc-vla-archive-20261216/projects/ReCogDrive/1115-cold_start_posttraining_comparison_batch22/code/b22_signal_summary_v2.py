"""Aggregate actual RL branch statistics; reference gradients never count as policy signal."""
from b22_common_v1 import *
import argparse,math

def analyze(group,trial,scope,task,limit=None):
    import numpy as np
    source=ROOT/'runs'/group/trial/scope/'attempts'/task
    init=read(source/'INITIALIZATION.json');world=init['world'];fields=['reward_mean','reward_SD_mean','zero_variance_group_fraction',
        'nonzero_advantage_group_fraction','actual_policy_logprob_gradient_group_fraction','actual_policy_logprob_gradient_candidate_fraction',
        'policy_loss','reference_BC_loss']
    all_values={k:[] for k in fields};steps=[];invalid=0;sources=[]
    for rank in range(world):
        path=source/f'rank{rank:02d}_UPDATES.jsonl';sources.append(ref(path));updates=[]
        with path.open() as f:
            for line in f:
                row=json.loads(line)
                if limit is not None and row['update']>limit:continue
                assert math.isfinite(row['gradient']);updates.append(row['update'])
                for item in row['details']:
                    if not item['valid']:invalid+=1;continue
                    assert item['policy_hook_excludes_reference_branch']
                    for key in fields:
                        assert math.isfinite(item[key]);all_values[key].append(item[key])
        assert updates;steps.append(updates)
    assert all(v==steps[0] for v in steps),('rank_update_coverage_mismatch',group,trial)
    size=len(all_values['reward_mean']);assert size>0
    stats={k:dict(mean=float(np.mean(v)),quantiles=np.quantile(v,[0,.25,.5,.75,1.]).tolist()) for k,v in all_values.items()}
    return dict(status='PASS_B22_MEASURED_RL_SIGNAL_SUMMARY',time=stamp(),group=group,trial=trial,scope=scope,task=task,
        world=world,updates=steps[0],valid_groups=size,padded_groups_excluded=invalid,statistics=stats,
        sources=sources,group_size=8,parameter_gradient_not_inferred_from_hook=True,
        actual_policy_hook_excludes_reference_branch=True,
        signal_meaning='logprob derivative can be nonzero while parameter gradients cancel; separate independent parameter-gradient probes apply',
        summaries_are_observed_training_statistics_not_quality_improvement_claim=True)

def main(a):
    begin=time.monotonic();cpu=time.process_time()
    d=analyze(a.group,a.trial,a.scope,a.task,a.limit)
    d.update(analysis_wall_seconds=time.monotonic()-begin,analysis_CPU_seconds=time.process_time()-cpu,analysis_GPU_hours=0)
    out=ROOT/'analysis/rl_signal'/a.group/(a.task+('_U'+str(a.limit) if a.limit else '')+'.json')
    if out.exists():assert read(out)['valid_groups']==d['valid_groups']
    else:save(out,d)
    print('B22_ACTUAL_POLICY_SIGNAL_SUMMARIZED',a.group,d['valid_groups'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--trial',required=True)
    p.add_argument('--scope',required=True);p.add_argument('--task',required=True);p.add_argument('--limit',type=int)
    main(p.parse_args())
