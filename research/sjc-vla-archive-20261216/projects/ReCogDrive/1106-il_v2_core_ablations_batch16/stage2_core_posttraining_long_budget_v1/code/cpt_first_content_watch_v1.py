"""Once per route: verify substantive early formal progress, not just process liveness."""
from cpt_common_v1 import *
import math


def inspect(exp):
    cfg=read(ROOT/'configs'/(exp+'.json'))
    folder=ROOT/'runs'/exp/'formal'
    if not (folder/'LIVE.json').exists():
        return False
    live=read(folder/'LIVE.json')
    if live['completed']<32 or live['seconds']<300:
        return False
    target=1341 if cfg['kind']=='SFT' else 335
    prefix=f'U{target:08d}'
    candidates=list(folder.glob(prefix+'_INITIALIZATION.json'))+list((folder/'attempts').glob('*/'+prefix+'_INITIALIZATION.json'))
    assert candidates
    init_path=candidates[0]
    init=read(init_path)
    assert init['world']==16 and not init['engineering_only'] and init['inherited_updates']==0
    assert init['original_IL']==ref(IL/'resources/MODEL.json') and init['config']==cfg
    first=[read(init_path.parent/f'{prefix}_rank{k:02d}_FIRST_UPDATE.json') for k in range(16)]
    assert all(v['update']==1 and math.isfinite(v['gradient']) and math.isfinite(v['loss']) for v in first)
    assert all(all(math.isfinite(x) and x>0 for x in v['probe_gradients'].values()) for v in first)
    assert init['manifest']['trainable_parameters']==(1344669827 if cfg['kind']=='SFT' else 34329219)
    if cfg['kind']=='GRPO':
        for v in first:
            assert len(v['native_details'])==1
            d=v['native_details'][0]
            assert len(d['rewards'])==4 and all(len(a)==8 for a in d['rewards'])
            assert d['reference_own_original_projector'] and d['current_policy_trajectories']==32
            assert math.isfinite(d['BC']) and math.isfinite(d['policy_loss'])
    save(ROOT/'acceptance'/(exp+'_EARLY_FORMAL_CONTENT_V1.json'),dict(status='PASS_CPT_EARLY_FORMAL_CONTENT',
         time=stamp(),experiment=exp,initialization=ref(init_path),live_snapshot=live,
         first_rank_receipts=[ref(init_path.parent/f'{prefix}_rank{k:02d}_FIRST_UPDATE.json') for k in range(16)],
         real16_updates_and_original_initialization_verified=True,finite_grads_in_all_probed_modules=True,
         official_GRPO_groups_and_reference_verified=cfg['kind']=='GRPO',not_a_final_scientific_result=True))
    print('CPT_EARLY_FORMAL_CONTENT_PASS',exp,live['completed'],flush=True)
    return True


if __name__=='__main__':
    while True:
        complete=[]
        for exp in ['S248','S249','S250','S251']:
            exists=(ROOT/'acceptance'/(exp+'_EARLY_FORMAL_CONTENT_V1.json')).exists()
            complete.append(exists or inspect(exp))
        save(ROOT/'resources/early_content/LIVE.json',dict(status='MONITORING_ACTUAL_FORMAL_CONTENT',time=stamp(),pid=os.getpid(),passed=sum(complete)),replace=True)
        if all(complete):
            save(ROOT/'resources/early_content/COMPLETE.json',dict(status='PASS_ALL_FOUR_EARLY_CONTENT_CHECKS',time=stamp()))
            break
        time.sleep(30)
