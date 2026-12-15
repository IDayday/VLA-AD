"""Predeclared TUNE-only sufficiency rules; no TEST or fixed-epoch convergence claims."""
from b22_common_v1 import *

def plateau_at(points,end_epoch):
    earlier=[p for p in points if p['epoch']<=end_epoch]
    if len(earlier)<6:return False
    before=[p['ePDMS'] for p in earlier if p['epoch']<=end_epoch-5]
    tail=[p['ePDMS'] for p in earlier if end_epoch-5<p['epoch']<=end_epoch]
    assert len(tail)==5
    return max(tail)-max(before)<.05

def review(cfg,curve,extensions=()):
    step=cfg['updates_per_epoch'];points=sorted([dict(epoch=p['update']//step,ePDMS=p['ePDMS']) for p in curve if p['update']%step==0],key=lambda p:p['epoch'])
    assert points and [p['epoch'] for p in points]==list(range(1,points[-1]['epoch']+1))
    end=points[-1]['epoch'];minimum=20 if cfg['kind']=='SFT' else 10;prefix=cfg['schedule_updates']//step
    blocks=[dict(start_epoch=prefix,end_epoch=prefix+3,LR_multiple=.03),dict(start_epoch=prefix+3,end_epoch=prefix+6,LR_multiple=.01)]
    for e in extensions:
        for b in e['blocks']:
            assert b['start_update']%step==b['end_update']%step==0
            blocks.append(dict(start_epoch=b['start_update']//step,end_epoch=b['end_update']//step,LR_multiple=b['initial_LR_multiple']))
    accepted=[];last_factor=.1
    for b in blocks:
        if b['end_epoch']>end:continue
        before=[p['ePDMS'] for p in points if p['epoch']<=b['start_epoch']]
        inside=[p['ePDMS'] for p in points if b['start_epoch']<p['epoch']<=b['end_epoch']]
        plateau=plateau_at(points,b['start_epoch'])
        gain=max(inside)-max(before) if before and inside else None
        actual_drop=b['LR_multiple']<last_factor
        successful=actual_drop and plateau and len(inside)>=3 and gain is not None and gain<.05
        accepted.append(dict(**b,platform_before_drop=plateau,actual_learning_rate_decrease=actual_drop,improvement=gain,adequate_no_gain_drop=successful))
        last_factor=b['LR_multiple']
    adequate=[a for a in accepted if a['adequate_no_gain_drop']]
    two=False
    for a,b in zip(adequate,adequate[1:]):
        if b['start_epoch']<a['end_epoch'] or b['LR_multiple']>=a['LR_multiple']:continue
        old=max(p['ePDMS'] for p in points if p['epoch']<=a['start_epoch'])
        after=max(p['ePDMS'] for p in points if p['epoch']>a['start_epoch'])
        if after-old<.05:two=True
    platform=plateau_at(points,end)
    stop=end>=minimum and platform and two and last_factor<=.010001
    if stop:action=dict(type='STOP_AFTER_ALL_REQUIRED_FULL_TUNE',reason='minimum_course_platform_and_two_post_platform_low_LR_windows_pass')
    elif platform:
        still_valid=[]
        for attempt in adequate:
            before=max(p['ePDMS'] for p in points if p['epoch']<=attempt['start_epoch'])
            following=max(p['ePDMS'] for p in points if p['epoch']>attempt['start_epoch'])
            if following-before<.05:still_valid.append(attempt)
        needed=max(1,2-len(still_valid))
        # Two intentional LR drops after an observed platform, preserving optimizer
        # and sampling. The exact schedule is frozen before these updates run.
        action=dict(type='CONTINUE_SIX_EPOCH_TWO_DROPS' if needed==2 else 'CONTINUE_THREE_EPOCH_ONE_DROP',epochs=3*needed,factors=[last_factor*.3,last_factor*.1][:needed],
            reason='two_adequate_post_platform_LR_windows_not_yet_complete')
    else:action=dict(type='CONTINUE_THREE_EPOCHS',epochs=3,factors=[last_factor],reason='full_TUNE_curve_still_improves_or_platform_window_insufficient')
    return dict(end_epoch=end,minimum_epochs=minimum,last_five_epoch_platform=platform,low_LR_windows=accepted,
        two_qualified_post_platform_drops=two,latest_initial_LR_multiple=last_factor,action=action,
        TEST_used=False,missing_TUNE_cannot_establish_platform=True)

if __name__=='__main__':
    cfg=dict(kind='SFT',updates_per_epoch=10,schedule_updates=100)
    curve=[dict(update=10*e,ePDMS=80+(min(e,3)/10)) for e in range(1,21)]
    assert review(cfg,curve)['action']['type']=='STOP_AFTER_ALL_REQUIRED_FULL_TUNE'
    cfg2=dict(kind='GRPO',updates_per_epoch=10,schedule_updates=20)
    result=review(cfg2,curve[:10]);assert result['action']['type']=='CONTINUE_SIX_EPOCH_TWO_DROPS'
    ext=dict(blocks=[dict(start_update=100,end_update=130,initial_LR_multiple=.003),dict(start_update=130,end_update=160,initial_LR_multiple=.001)])
    assert review(cfg2,curve[:16],[ext])['action']['type']=='STOP_AFTER_ALL_REQUIRED_FULL_TUNE'
    cfg3=dict(kind='GRPO',updates_per_epoch=10,schedule_updates=30)
    flat=[dict(update=10*e,ePDMS=80.) for e in range(1,14)]
    one=review(cfg3,flat[:10]);assert one['action']['type']=='CONTINUE_THREE_EPOCH_ONE_DROP'
    gap=dict(blocks=[dict(start_update=100,end_update=130,initial_LR_multiple=.003)])
    assert review(cfg3,flat[:13],[gap])['action']['type']=='STOP_AFTER_ALL_REQUIRED_FULL_TUNE'
    rising=[dict(update=10*e,ePDMS=80+e) for e in range(1,21)]
    assert review(cfg,rising)['action']['type']=='CONTINUE_THREE_EPOCHS'
    save(ROOT/'acceptance/TUNE_SUFFICIENCY_RULE_UNIT_V3.json',dict(status='PASS_B22_TUNE_ONLY_PLATFORM_AND_CONTINUATION_RULES',time=stamp(),
        tests=['stable_after_two_qualified_drops','budget_prefix_not_platform','extra_two_post_platform_windows','still_improving_continues','one_valid_prior_drop_needs_only_one_more','stable_gap_does_not_discard_valid_LR_attempt'],no_MODEL_or_TEST_read=True))
    print('B22_TUNE_ONLY_RULES_PASS')
