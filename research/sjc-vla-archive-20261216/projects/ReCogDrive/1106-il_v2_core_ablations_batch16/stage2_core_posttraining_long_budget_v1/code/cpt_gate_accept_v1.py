"""Independent real16 gate: exposures, DDP updates, losses, and full recovery state."""
from cpt_common_v1 import *
import argparse, math


def main(a):
    import numpy as np
    cfg=read(ROOT/'configs'/(a.experiment+'.json'))
    run=ROOT/'runs'/a.experiment/a.scope
    source=run/f'U{a.updates:08d}_COMPLETE.json'
    proof=read(source)
    assert proof['world']==16 and proof['engineering_only']
    assert proof['actual_updates']==a.updates and proof['completed_updates']==a.updates
    finals=proof['rank_statistics']
    assert len(finals)==16 and sum(v['exposures'] for v in finals)==a.updates*64
    origins=sum(v['hard_origin'] for v in finals)
    assert origins==(a.updates*32 if cfg['sampling']=='H50' else 0)
    first=[read(run/f'U{a.updates:08d}_rank{k:02d}_FIRST_UPDATE.json') for k in range(16)]
    assert all(v['update']==1 and math.isfinite(v['loss']) and math.isfinite(v['gradient']) for v in first)
    for v in first:
        assert all(value is not None and math.isfinite(value) for value in v['probe_gradients'].values())
    keys=first[0]['parameter_changes']
    for key in keys:
        assert len({v['parameter_changes'][key] for v in first})==1,key
    for final in finals:
        assert all(v>0 and math.isfinite(v) for v in final['cumulative_probe_changes'].values()),final
    assert ref(proof['weights']['path'])==proof['weights']
    # Full-state inspection happens on the CPU gate, not by trusting process exit.
    import torch
    saved=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    assert saved['world']==16 and len(saved['rank_rng'])==16
    assert saved['completed_updates']==a.updates and saved['next_epoch_offset']==a.updates
    assert saved['config']==cfg and saved['optimizer']['state'] and saved['scaler']
    assert saved['scheduler']['global_update']==a.updates
    for rng in saved['rank_rng']:
        assert all(k in rng for k in ['torch','cuda','numpy','python'])
    save(ROOT/'acceptance'/(a.experiment+'_GATE16_V1.json'),dict(status='PASS_CPT_TRUE16_NATIVE_TRAINING_AND_RECOVERY',
         experiment=a.experiment,source=ref(source),config=ref(ROOT/'configs'/(a.experiment+'.json')),
         world=16,global_batch=64,updates=a.updates,exposures=a.updates*64,
         hard_origin=origins,all_rank_probe_updates_equal=True,all_probe_modules_updated=True,
         full_optimizer_RNG_sampler_scheduler_present=True,engineering_not_formal=True,
         peak_GiB=max(v['peak_GiB'] for v in finals),seconds=max(v['training_seconds'] for v in finals)))
    print('CPT_TRUE16_GATE_PASS',a.experiment,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',required=True)
    p.add_argument('--scope',default='gate16_v1')
    p.add_argument('--updates',type=int,default=16)
    main(p.parse_args())
