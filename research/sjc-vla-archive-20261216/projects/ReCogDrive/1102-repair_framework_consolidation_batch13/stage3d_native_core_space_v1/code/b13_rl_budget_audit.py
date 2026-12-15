"""Independent budget, rank, sampling and checkpoint audit for all five RL courses."""
from b13_common import *
import math

def main():
 import numpy as np
 base=ROOT/'stage5_synthetic_rl';selection=read(base/'LONG_BASE_SELECTION.json');data=read(base/'resources/LONG_DATA.json');syn=read(data['synthetic_source']['path'])['TRAIN'];real=data['REAL'];groups=[];intervals=[];reference=set();projector=set()
 assert len(selection['rows'])==60 and selection['all_configurations_received3072updates']
 for name in sorted({r['name'] for r in selection['rows']}):
  cfg=read(ROOT/f'configs/synthetic_rl_long/{name}.json');fraction=cfg['real_fraction'];calibrated=np.load(cfg['exposure_order']) if cfg.get('exposure_order') else None;rows=[]
  for seg in range(12):
   folder=base/('runs/formal/segment00' if name=='PURE_SYN' and seg==0 else f'runs/long/{name}/segment{seg:02d}');done=read(folder/'COMPLETE.json');assert not done['engineering_only'] and done['completed_updates']==256*(seg+1) and done['exposed_scenes']==8192 and done['reference_and_projector_frozen'] and not done['changed_original_file'];first=[read(folder/f'rank{rank:02d}_FIRST_UPDATE.json') for rank in range(16)];last=[read(folder/f'rank{rank:02d}_FINAL.json') for rank in range(16)];assert len({r['weights_sha256'] for r in last})==1 and all(r['completed_updates']==256*(seg+1) for r in last)
   reference.update(r['reference_hash'] for r in last);projector.update(r['frozen_projector_hash'] for r in last)
   assert all(math.isfinite(r['gradient']) and r['gradient']>0 and math.isfinite(r['loss']) and r['group_size']==8 for r in first);assert all(math.isfinite(r['loss']) and math.isfinite(r['gradient']) for r in done['trace'])
   assert any(r['gradient']>0 for r in done['trace']);globals_=[r['global_metrics'] for r in done['trace'] if 'global_metrics' in r]
   if globals_:assert any(r['reward_std']>0 for r in globals_)
   step=seg*256;epoch=step//1024;offset=step%1024;nr=round(32*fraction);ns=32-nr
   if calibrated is not None:expected=[syn[int(i)] for i in calibrated[step*32:(step+1)*32]]
   else:
    ss=np.random.default_rng(20261113+epoch).permutation(len(syn));rr=np.random.default_rng(2026111325+epoch).permutation(len(real));expected=[real[int(i)] for i in rr[offset*nr:(offset+1)*nr]]+[syn[int(i)] for i in ss[offset*ns:(offset+1)*ns]]
   assert len(expected)==32
   for rank,row in enumerate(first):
    expected_ids=[r.get('sample_id',r.get('token')) for r in expected[rank::16]]
    if 'local_sample_identities' in row:assert row['local_sample_identities']==expected_ids,(name,seg,rank)
    else:assert name=='PURE_SYN' and seg==0 and row['global_data_indices']==ss[:32][rank::16].tolist()
   score=next(r for r in selection['rows'] if r['name']==name and r['updates']==256*(seg+1));receipt=read(score['evaluation']['path']);assert receipt['scenes']==17475 and abs(receipt['PDMS']-score['TUNE'])<1e-12
   intervals.append((min(r['time'] for r in first),done['time'],name,seg));rows.append(dict(segment=seg,updates=256*(seg+1),exposures=8192,TUNE=score['TUNE'],all16_rank_gradients_positive=True,all16_weights_identical=True,first_global_batch_exact=True,global_reward_trace=bool(globals_),source=ref(folder/'COMPLETE.json')))
  groups.append(dict(name=name,updates=3072,exposures=98304,real_exposures=round(98304*fraction),synthetic_exposures=round(98304*(1-fraction)),rows=rows))
 assert len(reference)==len(projector)==1
 intervals.sort()
 for previous,current in zip(intervals,intervals[1:]):assert previous[1]<=current[0],(previous,current)
 best=max(selection['rows'],key=lambda r:(r['TUNE'],-r['updates']));assert best==selection['best_non_E0']
 atomic(base/'BUDGET_ACCEPTANCE.json',dict(status='PASS_B13_FIVE_RL_COURSES_FULL_BUDGET_RANKS_AND_SAMPLING',time=stamp(),groups=groups,checkpoints=60,total_updates=15360,total_scene_exposures=491520,maximum_parallel_RL_training_nodes_verified=1,reference_hash=next(iter(reference)),projector_hash=next(iter(projector)),best_non_E0_by_full_TUNE=True,first_pure_segment_global_metrics_unavailable_but_rank_rewards_preserved=True,not_all_training_steps_samplelogged=True,source_code=ref(Path(__file__))),True);print('RL_FULL_BUDGET_AND_RANK_AUDIT_PASS',flush=True)

if __name__=='__main__':main()
