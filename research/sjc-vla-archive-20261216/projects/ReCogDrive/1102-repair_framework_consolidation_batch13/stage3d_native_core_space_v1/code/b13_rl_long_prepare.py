"""Representative full source pool and natural real replay; freeze adequate three-epoch budget."""
from b13_common import *
BASE=ROOT/'stage5_synthetic_rl'
def main():
 check_code();import numpy as np
 meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');ordinary=read(W/'1028-drivor_trajectory_selection_batch8/manifests/ORDINARY.json')['rows'];ids=np.random.default_rng(2026111325).choice(meta['indices']['TRAIN'],32768,replace=False);real=[dict(ordinary[int(i)],domain='REAL_REPLAY',real_index=int(i)) for i in ids];data_path=BASE/'resources/LONG_DATA.json';atomic(data_path,dict(status='READY_B13_RL_LONG_NATURAL_SOURCE_DATA',time=stamp(),synthetic_source=ref(BASE/'resources/source_v2/DATA32.json'),REAL=real,real_source_sampling='uniform natural realTRAIN32768; no outcome filtering',synthetic_sampling='original32768source-distinct representatives; new without-replacement order each epoch',real_replay_only_not_pure_real_control=True),True)
 engineering=ROOT/'configs/synthetic_rl_long/ENGINEERING_LOGGING16.json';atomic(engineering,dict(name='ENGINEERING_LOGGING16',real_fraction=.25,data=str(data_path),engineering_only=True),True)
 rows=[]
 for name,fraction in [('PURE_SYN',0.),('REAL25_LONG',.25),('REAL50_LONG',.5)]:
  cfg=dict(name=name,real_fraction=fraction,data=str(data_path),minimum_total_updates=3072,global_batch=32,equivalent_natural_exposure_epochs=3,maximum_parallel_RL_nodes=1,initialization='originalRL Base; optimizer fresh at E0; PURE_SYN reuses exactly matching existing first256 updates',reference='fixed originalRL',sampling='source-level natural; mixed batch fractions exact; no quality balancing',all256update_checkpoints_full_TUNE=True,no_TEST_selection=True,short_pilot_not_a_negative_conclusion=True)
  path=ROOT/f'configs/synthetic_rl_long/{name}.json';atomic(path,cfg,True);rows.append(ref(path))
 # The first pure segment must agree exactly with the original engineering-accepted sequence.
 data=read(BASE/'resources/source_v2/DATA32.json');order=np.random.default_rng(20261113).permutation(len(data['TRAIN']));first=read(BASE/'runs/formal/segment00/rank00_FIRST_UPDATE.json');assert first['global_data_indices']==order[:32][::16].tolist()
 for epoch in range(3):assert len(set(np.random.default_rng(20261113+epoch).permutation(32768).tolist()))==32768
 atomic(BASE/'resources/LONG_EXPERIMENTS.json',dict(status='FROZEN_B13_ADEQUATE_RL_BUDGET_AND_RATIOS',time=stamp(),models=rows,minimum_updates_each=3072,reference_E0_retained=True,select_best_non_E0_by_full_TUNE_even_without_gain=True),True);print('RL_LONG_PREPARED',flush=True)
if __name__=='__main__':main()
