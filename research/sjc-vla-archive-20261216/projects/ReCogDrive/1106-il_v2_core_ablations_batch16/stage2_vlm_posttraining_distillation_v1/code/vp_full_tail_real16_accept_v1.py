"""CPU inspection of the first full-language formal tail checkpoint, not a model run."""
from vp_common_v2 import *

def main():
    run=ROOT/'runs/S241/formal/segment06';path=run/'checkpoints/step000128.pt'
    print('FULL_LANGUAGE_TAIL_FORMAL16_WAITING_FOR_CHECKPOINT128',flush=True)
    while not path.exists():time.sleep(60)
    setup('full_tail_actual16_state_audit');import torch
    current=read(run/'INITIALIZATION.json');prior=read(ROOT/'runs/S241/formal/segment05/INITIALIZATION.json')
    assert current['world']==16 and current['manifest']['trainable_parameters']==1310930816
    assert current['frozen_digest']==prior['frozen_digest']
    dsw=read(ROOT/'acceptance/FULL_LANGUAGE_TAIL_DSW_V1.json');parent=read(ROOT/'runs/S241/formal/segment05/COMPLETE.json')
    assert dsw['optimizer_steps_before']==[8046] and parent['world']==16
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['segment']==6 and state['next_step']==128 and state['completed_updates']==8174
    assert len(state['rank_rng'])==16 and all(set(r)=={'torch','cuda','numpy','python'} for r in state['rank_rng'])
    states=state['optimizer']['state'];assert len(states)==dsw['optimizer_state_count']==339
    assert {int(v['step']) for v in states.values()}=={8174}
    assert state['actor_digest']!=parent['rank_statistics'][0]['actor_digest']
    lr=[g['lr'] for g in state['optimizer']['param_groups']]
    save(ROOT/'acceptance/FULL_LANGUAGE_TAIL_ACTUAL16_CHECKPOINT128_V1.json',dict(
        status='PASS_FULL_LANGUAGE_TAIL_ACTUAL16_CHECKPOINT_CONTINUITY',experiment='S241',world=16,
        optimizer_states=339,optimizer_step_before=8046,optimizer_step_now=8174,checkpoint_segment_step=128,
        collected_rank_RNG_states=16,frozen_digest_unchanged=True,actor_changed=True,learning_rates=lr,
        initialization=ref(run/'INITIALIZATION.json'),checkpoint=ref(path),
        actual_trainer=ref(ROOT/'code/vp_train_tail_v1.py'),single_card_precheck=ref(ROOT/'acceptance/FULL_LANGUAGE_TAIL_DSW_V1.json'),
        full_segment_exposure_and_final_weights_still_require_independent_acceptance=True,time=stamp()))
    print('FULL_LANGUAGE_TAIL_FORMAL16_CHECKPOINT_ACCEPTED',flush=True)

if __name__=='__main__':main()
