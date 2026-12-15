"""Prepare matched per-execution Base33 F and the timing-frozen optional N."""
from pathlib import Path
import argparse
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT.parent/'feedback/S2/S202_BASE33/K32/merged/v1/L0/COMPLETE.json'
    original=read(ROOT/'configs/S201_NORMAL.json')
    points=[33]
    frozen=ROOT/'resources/S202_BUDGET_N_FROZEN_V1.json'
    if frozen.exists():
        budget=read(frozen)
        assert budget['status']=='FROZEN_ONE_OPTIONAL_BASE_BUDGET_POINT_BY_RAW_TIMING'
        assert budget['selected_N'] in [2,4,8,16,33]
        if budget['selected_N']!=33:points.append(budget['selected_N'])
    paths=[]
    for count in points:
        for seed in ([20261027,20261026,20261028] if count==33 else [20261027]):
            cfg=dict(original)
            cfg.update(name=f'B16_S202_BASE{count}_S{seed}',seed=seed,K=count-1,
                feedback=str(source),behavior_teacher=str(source),delta_path=str(source.parent/'delta.npy'),
                source_baseline=ref(ROOT.parent/'resources/NEW_BASELINE.json'),
                query_source='BASE33',candidate_input='actual current-noise zero-intervention G trajectories',
                actual_trajectory_labels='actual visible-noise components and conditional marginal',
                labels='actual per-noise labels; (global_scene_index + epoch - 1) % 5',
                selection_protocol='reselect independently for each actual current candidate set',
                Base_independent_noise=True,candidate_count=count,
                candidate_prefix=list(range(count)),
                noise_mapping='j=0: noise=n; j>0: noise=1000003+32*n+j-1; SHA256 token|20261008|noise',
                zero_intervention=True,no_A_training=True,auxiliary_not_used=True,
                S209_repeat=seed!=20261027,repeat_priority=250 if seed!=20261027 else 140)
            if count!=33:cfg['timing_frozen_N']=ref(frozen)
            target=ROOT/f'configs/S202_BASE{count}_S{seed}.json'
            if target.exists():assert read(target)==cfg
            else:save(target,cfg)
            paths.append(str(target))
    print('BASE_MATCHED_F_CONFIGS_READY',paths,flush=True)

if __name__=='__main__':main()
