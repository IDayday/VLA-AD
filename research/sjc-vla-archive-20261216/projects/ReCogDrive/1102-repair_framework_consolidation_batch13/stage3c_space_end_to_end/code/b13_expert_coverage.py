"""R7: TRAIN-only subset choice, then fixed-subset complete behaviour coverage; no scorer."""
from b13_common import *
def main():
 check_code();import numpy as np,itertools
 cfg=read(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json');assert read(ROOT/'stage1_workflow/WORKFLOW_SPEC.json')['lambda_fixed']==1.5;source=read(ROOT/'stage2_strength/L15/merged/COMPLETE.json');scores=np.load(source['components']['path'],mmap_mode='r');meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');means=np.array(scores[:,:,:,0].mean(2)*100);train=np.array(meta['indices']['TRAIN']);libraries=[]
 for size in [1,2,4,8]:
  best=None
  for experts in itertools.combinations(range(1,9),size):
   ids=[0]+list(experts);value=float(means[train][:,ids].max(1).mean())
   if best is None or value>best[0]:best=(value,ids)
  rows=[]
  for pop in ['TRAIN','TUNE','TEST']:
   ix=np.array(meta['indices'][pop]);values=means[ix][:,best[1]];rows.append(dict(population=pop,scenes=len(ix),Base_PDMS=float(means[ix,0].mean()),Oracle_PDMS=float(values.max(1).mean()),delta=float((values.max(1)-means[ix,0]).mean()),not_ordinary_or_reduced_cost=True))
  libraries.append(dict(nonBase_experts=size,slots=best[1],selection='TRAIN fixed-scene five-noise Oracle only; no TUNE/TEST selection',rows=rows))
 drop=[]
 for expert in range(1,9):
  selected=[k for k in range(9) if k!=expert]
  for pop in ['TRAIN','TUNE','TEST']:
   ix=np.array(meta['indices'][pop]);loss=means[ix].max(1)-means[ix][:,selected].max(1);drop.append(dict(expert=expert,population=pop,scenes=len(ix),full_minus_leave_one_out_PDMS=float(loss.mean()),strict_unique_best_scenes=int((loss>1e-8).sum()),loss_above_one_point_scenes=int((loss>1).sum())))
 atomic(ROOT/'stage3_ablations/EXPERT_COVERAGE/ACCEPTANCE.json',dict(status='PASS_B13_R7_FULL_BEHAVIOR_EXPERT_COMPLEMENTARITY',time=stamp(),source=ref(ROOT/'stage2_strength/L15/merged/COMPLETE.json'),fixed_subsets=libraries,leave_one_out=drop,all_results_are_offline_Oracle=True,joint_scorer_not_retrained_or_rescored=True,not_claiming_online_small_library_scores_or_latency=True),True)
if __name__=='__main__':main()
