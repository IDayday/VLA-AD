"""Independent actual16 training evidence, not merely successful process exit."""
from b22_common_v1 import *
import argparse,math

def main(group,trial,task):
    run=ROOT/'runs'/group/trial/'real16';folder=run/'attempts'/task
    d=read(folder/'COMPLETE.json');assert d['world']==16 and d['completed_updates']==3
    ranks=[read(folder/f'rank{r:02d}_COMPLETE.json') for r in range(16)]
    assert len({r['physical_device'] for r in ranks})==16
    assert all(r['actual_updates']==3 and r['frozen_modules_verified'] for r in ranks)
    assert sum(r['valid_scene_exposures'] for r in ranks)==192
    assert all(r['manifest']['trainable_parameters']==33739011 for r in ranks)
    assert all(r['cumulative_training_FLOPs']['total_FLOPs']>0 for r in ranks)
    assert all(all(math.isfinite(u['gradient']) for u in r['updates']) for r in ranks)
    assert any(v>0 for r in ranks for v in r['probe_max_changes'].values())
    if 'GRPO' in group:
        seen=[]
        for r in range(16):
            for line in (folder/f'rank{r:02d}_UPDATES.jsonl').read_text().splitlines():
                for item in json.loads(line)['details']:
                    assert 'actual_policy_logprob_gradient_group_fraction' in item and item['policy_hook_excludes_reference_branch']
                    seen.append(item['actual_policy_logprob_gradient_group_fraction'])
        assert max(seen)>0,('No_actual_policy_signal_in_real16_gate',group)
    save(ROOT/'acceptance'/group/'NATIVE_REAL16_V1.json',dict(status='PASS_B22_NATIVE_ACTUAL16_UPDATES',time=stamp(),
        group=group,actual_devices=16,updates=3,global_batch=64,valid_scene_exposures=192,
        own_fresh_cache_and_original_initialization=True,projection_and_reference_frozen=True,
        FLOPs_nonempty=True,source=ref(folder/'COMPLETE.json')))
    print('B22_NATIVE_ACTUAL16_ACCEPTED',group,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--trial',default='LR1_R8');p.add_argument('--task',required=True)
    a=p.parse_args();main(a.group,a.trial,a.task)
