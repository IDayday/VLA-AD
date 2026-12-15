"""Accept continuous actual16 updates before deploying CPU-anchor reuse."""
from b22_common_v1 import *
import math,statistics
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def main():
    target=ROOT/'acceptance/SHARED_CPU_ANCHORS_NATIVE32_REAL16_V1.json'
    if target.exists():return
    ident='b22_shared_CPU_anchors_native32_real16_v1'
    outcome=read(POOL/'results'/(ident+'.json'));assert outcome['status']=='COMPLETE'
    run=ROOT/'runs/B22-GRPO-NAT/LR1_R8/shared_engineering_v1/attempts'/ident
    end=read(run/'COMPLETE.json');ranks=end['ranks']
    assert end['world']==16 and end['completed_updates']==32 and end['starting_update']==0
    assert len(ranks)==16 and len({r['physical_device'] for r in ranks})==16
    assert sum(r['valid_scene_exposures'] for r in ranks)==32*64
    assert all(r['actual_updates']==32 and r['frozen_modules_verified'] and r['manifest']['trainable_parameters']==33739011 for r in ranks)
    assert all(r['cumulative_training_FLOPs']['total_FLOPs']>0 for r in ranks)
    assert any(v>0 for r in ranks for v in r['probe_max_changes'].values())
    rates=[];signal=[]
    for rank in range(16):
        rows=[json.loads(v) for v in (run/f'rank{rank:02d}_UPDATES.jsonl').read_text().splitlines()]
        assert [v['update'] for v in rows]==list(range(1,33))
        assert all(math.isfinite(v['gradient']) and all(math.isfinite(d['loss']) for d in v['details']) for v in rows)
        rates.append((rows[-1]['seconds']-rows[7]['seconds'])/24)
        for v in rows:
            for d in v['details']:
                assert d['policy_hook_excludes_reference_branch']
                signal.append(d['actual_policy_logprob_gradient_group_fraction'])
    assert max(signal)>0
    start=read(POOL/'claims'/ident/'STARTED.json')['time']
    seconds=(datetime.datetime.fromisoformat(outcome['time'])-datetime.datetime.fromisoformat(start)).total_seconds()
    steady=max(rates)
    initialization=max(0.,seconds-32*steady)*16/3600
    proof=read(ROOT/'acceptance/SHARED_CPU_ANCHORS_REAL16_V1.json')
    assert proof['status']=='PASS_B22_SHARED_CPU_ANCHORS_ACTUAL16_EXACT_GRADIENT_PARITY'
    save(target,dict(status='PASS_B22_SHARED_ANCHOR_CONTINUOUS_ACTUAL16_UPDATES',time=stamp(),actual_devices=16,
        updates=32,valid_scene_exposures=2048,steady_window_updates=[9,32],steady_max_rank_seconds_per_update=steady,
        per_rank_seconds_per_update=rates,GPU_initialization_hours_estimate=initialization,
        actual_task_GPU_hours=seconds*16/3600,source=ref(run/'COMPLETE.json'),gradient_parity=ref(ROOT/'acceptance/SHARED_CPU_ANCHORS_REAL16_V1.json'),
        frozen_modules_verified=True,policy_branch_signal_nonzero=True,engineering_weight_not_scientific_candidate=True,
        formal_training_restarts_from_original_IL=True))
    print('B22_SHARED_CPU_ANCHORS_CONTINUOUS16_ACCEPTED',steady,flush=True)

if __name__=='__main__':main()
