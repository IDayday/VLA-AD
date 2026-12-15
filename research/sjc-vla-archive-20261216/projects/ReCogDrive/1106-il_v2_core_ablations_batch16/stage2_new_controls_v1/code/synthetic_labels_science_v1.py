"""Inspect actual labels, including exact official replay, before long CPU passes finish."""
from s215_common_v1 import *
import lzma,pickle,numpy as np
Q=Path('/mnt/workspace/compute-pool/pools/main')
def main():
 setup('synthetic_actual_labels_science_v1','metric')
 from nv2_common import scoring,sampling
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 sim,scorer,traffic=scoring();done=set()
 fields=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','driving_direction_compliance','history_comfort']
 while len(done)<2:
  for short,domain in [('s216','enterprise'),('s217','SimScale')]:
   if short in done:continue
   starts=[];all_complete=True
   for shard in range(4):
    ident=f'b16_{short}_component_labels_p{shard:02d}_v4';p=Q/'claims'/ident/'STARTED.json';r=Q/'results'/(ident+'.json')
    if p.exists():starts.append(datetime.datetime.fromisoformat(read(p)['time']).timestamp())
    if r.exists():assert read(r)['status']=='COMPLETE',(ident,'Actual label failure')
    else:all_complete=False
   if not starts:continue
   elapsed=time.time()-min(starts)
   if elapsed<300 and not all_complete:continue
   folder=ROOT/'synthetic_feedback_v1'/domain;paths=list((folder/'cases').glob('*/COMPLETE.json'))[:2]
   if not paths:
    assert elapsed<900,(domain,'No actual label cases after fifteen minutes');continue
   checks=[]
   for path in paths:
    d=read(path);assert d['frame_type']=='SYNTHETIC' and not d['engineering_only'] and d['no_old_RL_scores']
    count=33 if domain=='SimScale' else 1;assert d['candidates']==count and d['noises']==5
    z=np.load(d['arrays']['path']);assert z['components'].shape==(count,5,6) and z['valid'].all()
    assert z['states'].dtype==np.float64 and np.isfinite(z['states']).all()
    assert np.isfinite(z['singleton_ePDMS']).all() and z['components'].min()>=0 and z['components'].max()<=1
    generation=read(d['generation']['path']);assert generation['IL_head_identity']['all_action_head_tensors_exact']
    plans=np.load(generation['arrays']['path'])['G5_actual'];cache_ref=read(d['cache']['path'])
    with lzma.open(cache_ref['cache']['path'],'rb') as f:cache=pickle.load(f)
    assert cache.human_trajectory is None
    errors=[]
    for k,noise in [(0,0),(count-1,4)]:
     frame,states=pdm_score(cache,Trajectory(plans[k,noise]),sampling(),sim,scorer,traffic)
     val=np.asarray([frame.iloc[0][key] for key in fields]);e=[float(abs(val-z['components'][k,noise]).max()),float(abs(states-z['states'][k,noise]).max()),float(abs(scorer._weighted_metrics[:,1]-z['weighted_metrics'][k,noise]).max())]
     assert max(e)<1e-10,e;errors.append(dict(candidate=k,noise=noise,errors=e))
    checks.append(dict(case=ref(path),official_replay=errors))
   save(ROOT/'resources/synthetic_reviews'/f'{short}_ACTUAL_LABEL_EARLY_REPLAY_V1.json',dict(
    status='PASS_FRESH_SYNTHETIC_OFFICIAL_COMPONENT_AND_STATE_REPLAY',domain=domain,elapsed_seconds=elapsed,
    within_target_window=elapsed<=600,checks=checks,full_final_coverage_still_required=True))
   done.add(short);print('SYNTHETIC_ACTUAL_LABEL_SCIENCE_REPLAY_PASS',domain,elapsed,flush=True)
  if len(done)<2:time.sleep(60)
 print('BOTH_SYNTHETIC_DOMAIN_ACTUAL_LABEL_REPLAY_REVIEWED',flush=True)
if __name__=='__main__':main()
