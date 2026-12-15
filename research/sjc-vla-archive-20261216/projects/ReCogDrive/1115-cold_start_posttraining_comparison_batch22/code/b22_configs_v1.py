"""Freeze finite learning-rate opportunities; no TEST or score input."""
from b22_common_v1 import *
import math

def main():
    for group in GROUPS:
        kind='SFT' if '-SFT-' in group else 'GRPO'
        rates=[3e-6,1e-5,3e-5] if kind=='SFT' else [1e-5,3e-5,1e-4]
        updates=2682 if kind=='SFT' else 672
        trials=[]
        for j,rate in enumerate(rates):
            cfg=dict(group=group,trial=f'LR{j+1}',kind=kind,sampling=group.rsplit('-',1)[1],
                seed=SEED,global_batch=64,microbatch=1,updates_per_epoch=math.ceil(85813/64),
                initial_lr=rate,schedule_updates=updates,target_updates=updates,
                checkpoints=[1341,2682] if kind=='SFT' else [336,672],
                optimizer='AdamW',betas=[.9,.999],weight_decay=.01,gradient_clip=1.,
                reference_BC_coefficient=.1,native_candidates=8,reward_processes_per_rank=2,
                public_original_initialization=ref(ROOT/'manifests/ORIGINAL_MODELS_V1.json'),
                actual_nominal_epoch_scenes=85813,valid_tail_not_counted_as_exposure=True,
                search_only=True,no_historical_head_weights=True)
            path=ROOT/'configs'/group/(cfg['trial']+'.json')
            if path.exists():assert read(path)==cfg
            else:save(path,cfg)
            trials.append(ref(path))
        path=ROOT/'configs'/group/'LR_GRID_V1.json'
        if not path.exists():save(path,dict(status='FROZEN_B22_LR_GRID',time=stamp(),group=group,trials=trials,
                panel=ref(ROOT/'manifests/LR_TUNE_PANEL_V1.json'),same_opportunity_within_algorithm=True))

if __name__=='__main__':main()
