"""CPU-only acceptance of the first128 real16 updates in the second tail."""
from vp_common_v2 import *
import argparse


def main(exp):
    path=ROOT/'runs'/exp/'formal/segment09/checkpoints/step000128.pt'
    while not path.exists():
        time.sleep(30)
    import torch
    tail_path=ROOT/f'configs/conditional_tails/{exp}_TAIL2_V1.json'
    tail=read(tail_path);cfg=read(ROOT/f'configs/{exp}.json')
    prior=Path(tail['predecessor_weights']['path'])
    assert ref(prior)==tail['predecessor_weights']
    before=torch.load(prior,map_location='cpu',weights_only=False,mmap=True)
    after=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    start=9*cfg['segment_steps']
    assert before['completed_updates']==start and after['completed_updates']==start+128
    assert after['segment']==9 and after['next_step']==128
    assert len(before['rank_rng'])==len(after['rank_rng'])==16
    assert set(before['actor'])==set(after['actor'])
    assert before['actor_digest']!=after['actor_digest']
    assert set(before['optimizer']['state'])==set(after['optimizer']['state'])
    assert sorted({int(v['step']) for v in before['optimizer']['state'].values()})==[start]
    assert sorted({int(v['step']) for v in after['optimizer']['state'].values()})==[start+128]
    for k,v in after['optimizer']['state'].items():
        old=before['optimizer']['state'][k]
        for name in ('exp_avg','exp_avg_sq'):
            assert v[name].shape==old[name].shape and torch.isfinite(v[name]).all()
    x=dict(before['config']);y=dict(after['config'])
    x.pop('continuation_tail',None);y.pop('continuation_tail',None)
    assert x==y==cfg
    assert after['config']['continuation_tail']==tail
    previous_init=read(ROOT/'runs'/exp/'formal/segment08/INITIALIZATION.json')
    new_init_path=ROOT/'runs'/exp/'formal/segment09/INITIALIZATION.json';new_init=read(new_init_path)
    assert new_init['world']==16 and new_init['frozen_digest']==previous_init['frozen_digest']
    assert new_init['manifest']['trainable_parameters']==previous_init['manifest']['trainable_parameters']
    live=read(ROOT/'runs'/exp/'formal/segment09/LIVE.json')
    assert live['completed']>=128 and live['language_gradient']>0
    for rank in range(16):
        state=after['rank_rng'][rank]
        assert set(state)==set(before['rank_rng'][rank])=={'torch','cuda','numpy','python'}
        assert state['torch'].shape==before['rank_rng'][rank]['torch'].shape
        assert state['cuda'].shape==before['rank_rng'][rank]['cuda'].shape
    save(ROOT/'acceptance'/f'{exp}_SECOND_TAIL_ACTUAL16_CHECKPOINT128_V1.json',dict(
        status='PASS_SECOND_TAIL_ACTUAL16_OPTIMIZER_RNG_AND_FROZEN_STATE',experiment=exp,world=16,
        actual_updates=128,optimizer_steps_before=start,optimizer_steps_after=start+128,
        optimizer_state_count=len(after['optimizer']['state']),all16_rank_rng_valid=True,
        frozen_digest_unchanged=True,actor_changed=True,source=ref(path),predecessor=ref(prior),
        initialization=ref(new_init_path),tail=ref(tail_path),no_GPU_computation=True,time=stamp()))
    print('SECOND_TAIL_ACTUAL16_CHECKPOINT128_PASS',exp,start,start+128,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);main(p.parse_args().experiment)
