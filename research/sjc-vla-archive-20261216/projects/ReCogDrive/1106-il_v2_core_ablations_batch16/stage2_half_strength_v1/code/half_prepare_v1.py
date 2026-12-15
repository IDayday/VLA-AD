"""Scale the actual frozen K32 bank, preserving all directions and grouping."""
from half_common_v1 import *
import copy

def main():
    import numpy as np
    main_path=B16/'resources/NEW_BASELINE.json';main=read(main_path);assert main['K']==32 and main['dose']==1. and main['native_alpha']==2. and main['native_cap_D0']==2.
    cfg=read(main['config']['path']);source=np.load(cfg['delta_path'],mmap_mode='r');assert source.shape==(115434,33,384) and source.dtype==np.float32
    unit=np.array(source[0]);assert not unit[0].any()
    for offset in range(0,len(source),512):assert np.array_equal(source[offset:offset+512],np.broadcast_to(unit,(min(512,len(source)-offset),33,384)))
    half=np.float32(.5)*unit;assert np.array_equal(half*2,unit) and not half[0].any()
    physical=np.sqrt(np.mean(half[1:].astype(np.float64)**2,axis=1));assert np.max(abs(physical-main['D0']))<1e-7
    folder=ROOT/'library';folder.mkdir(parents=True,exist_ok=False);artifact=folder/'LIBRARY.npz';np.savez(artifact,delta=half)
    library=folder/'LIBRARY.json';save(library,dict(status='FROZEN_B16_FIXED_CENTRE_LIBRARY',branch='S2',variant='S225_K32_L05_S20261027',kind='S225_HALF_STRENGTH',K=32,dimension=48,
        construction_seed=None,training_seed=20261027,dose=.5,D0=main['D0'],native_alpha=2.,native_cap_D0=2.,effective_alpha=1.,effective_cap_D0=1.,
        artifact=ref(artifact),physical_RMS=physical.tolist(),physical_delta_already_contains_outer_lambda=True,
        exact_main_directions_and_grouping_preserved=True,no_refit_or_new_search=True,source_main=ref(main_path),source_fit=main['fit'],source_selection=main['selection'],source_pairs=main['pairs']))
    base=B16/'feedback/S2/S225_K32_L05_S20261027'
    new=copy.deepcopy(cfg);new.update(name='B16_S225_K32_L05_S20261027',lambda_fixed=.5,workflow_root=str(ROOT/'workflow'),feedback=str(base/'K32/merged/v1/L0/COMPLETE.json'),
        behavior_teacher=str(base/'teacher/COMPLETE.json'),delta_path=str(base/'teacher/delta.npy'),source_baseline=ref(main_path),ablation_library=ref(library),
        initialization='same declared original IL G, zero noise adapter and native Nav1 F; fresh DIRECT3; no historical learned initialization',
        no_CEM=True,no_synthetic=True)
    new.pop('engineering_recovery',None)
    for key in ['seed','course','epochs','global_batch','learning_rate','reset_optimizer_at','teacher_count','driver_conditions','native_head_source','view']:assert new[key]==cfg[key]
    cp=ROOT/'config/S225_K32_L05.json';save(cp,new)
    save(ROOT/'resources/PREPARATION_V1.json',dict(status='PASS_S225_EXACT_HALF_MAIN_PHYSICAL_BANK',source_main=ref(main_path),source_config=ref(main['config']['path']),
        library=ref(library),config=ref(cp),source_delta=ref(cfg['delta_path']),full_115434_main_deltas_confirmed_constant=True,
        half_delta_exactly_half_main=True,Base_unchanged=True,all32_RMS=physical.tolist(),nominal_lambda=.5,effective_alpha=1.,effective_cap_D0=1.,
        one_training_seed=20261027,original_main_unchanged=True,retrain_A3_and_F_required=True,full_feedback_and_official_joint_policy_evaluation_required=True))
    print('S225_EXACT_HALF_MAIN_BANK_PREPARED',str(library),flush=True)

if __name__=='__main__':main()
