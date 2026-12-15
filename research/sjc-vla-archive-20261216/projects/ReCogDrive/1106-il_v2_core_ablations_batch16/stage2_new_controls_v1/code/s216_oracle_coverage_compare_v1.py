"""Read-only real candidate coverage and joint-oracle comparison, no new selection."""
from s215_common_v1 import *
import numpy as np

def main():
 baseline=read(B16/'resources/NEW_BASELINE.json');old=read(baseline['feedback']['path'])
 cfg=read(B16/'configs/NEW/S216_REAL_PLUS_ENTERPRISE.json');new=read(cfg['feedback'])
 meta=read(NV/'resources/DATA.json');oldown=np.load(old['arrays']['conditional_own'],mmap_mode='r');newown=np.load(new['arrays']['conditional_own'],mmap_mode='r')
 assert oldown.shape==newown.shape==(115434,33,5)
 oldrows={r['population']:r for r in old['rows']};newrows={r['population']:r for r in new['rows']};rows=[]
 for pop in ['TRAIN','TUNE','TEST']:
  ids=np.asarray(meta['indices'][pop]);a=np.asarray(oldown[ids]).mean(2);b=np.asarray(newown[ids]).mean(2)
  assert np.array_equal(a[:,0],b[:,0]);mx=a.max(1);nx=b.max(1)
  def description(v):
   best=v.max(1);positive=v[:,1:]-v[:,:1]>1e-8;high=v>=90;near=high & (v>=best[:,None]-1.)
   return dict(best_conditional_mean=float(best.mean()),no_candidate_ge70=int((best<70).sum()),
    no_candidate_ge90=int((best<90).sum()),only_one_candidate_ge90=int((high.sum(1)==1).sum()),
    at_least_two_ge90=int((high.sum(1)>=2).sum()),mean_candidates_ge90=float(high.sum(1).mean()),
    mean_positive_nonbase_experts=float(positive.sum(1).mean()),
    scenes_with_positive_expert=int(positive.any(1).sum()),
    mean_high_near_best_count=float(near.sum(1).mean()))
  oz=np.load(oldrows[pop]['result']['path']);nz=np.load(newrows[pop]['result']['path'])
  assert np.array_equal(oz['indices'],nz['indices']) and np.array_equal(ids,oz['indices'])
  v=oz['selected_ePDMS'].mean(1);w=nz['selected_ePDMS'].mean(1);difference=w-v
  assert abs(v.mean()-oldrows[pop]['Oracle_ePDMS'])<1e-9 and abs(w.mean()-newrows[pop]['Oracle_ePDMS'])<1e-9
  session=np.asarray([meta['rows'][int(i)]['session'] for i in ids]);unique=np.unique(session)
  sums=np.asarray([difference[session==s].sum() for s in unique]);counts=np.asarray([(session==s).sum() for s in unique])
  draw=np.random.default_rng(20261116).integers(0,len(unique),(5000,len(unique)))
  groups=[]
  for label,mask in [('Base<70',a[:,0]<70),('Base70to90',(a[:,0]>=70)&(a[:,0]<=90)),('Base>90',a[:,0]>90)]:
   groups.append(dict(group=label,scenes=int(mask.sum()),
    old_best_conditional_mean=float(mx[mask].mean()),new_best_conditional_mean=float(nx[mask].mean()),
    no_high_old=int((mx[mask]<90).sum()),no_high_new=int((nx[mask]<90).sum())))
  rows.append(dict(population=pop,scenes=len(ids),conditional_fixed_Base_neighbours=dict(old=description(a),new=description(b),
   newly_reach_ge90=int(((mx<90)&(nx>=90)).sum()),lose_ge90=int(((mx>=90)&(nx<90)).sum())),
   groups=groups,joint_Oracle=dict(old=float(v.mean()),new=float(w.mean()),delta=float(difference.mean()),
    session_paired95=np.quantile(sums[draw].sum(1)/counts[draw].sum(1),[.025,.975]).tolist(),sessions=len(unique)),
   old_Oracle=oldrows[pop]['result'],new_Oracle=newrows[pop]['result']))
 result=dict(status='COMPLETE_READONLY_S216_REAL_COVERAGE_AND_JOINT_ORACLE_COMPARISON',rows=rows,
  original_feedback=ref(baseline['feedback']['path']),synthetic_feedback=ref(cfg['feedback']),
  original_conditional_arrays=ref(old['arrays']['conditional_own']),new_conditional_arrays=ref(new['arrays']['conditional_own']),
  definitions=dict(candidate_quality='Own actual ePDMS at fixed Base neighbours, five-noise mean; not final joint-policy quality',
   high_threshold=90,near_best_epsilon=1.,positive_gain_epsilon=1e-8,bootstrap_replicates=5000,bootstrap_seed=20261116),
  same_K_33_including_Base=True,no_new_library_or_threshold_or_model_selected=True,
  no_repair_pool_or_training_changed=True,conditional_coverage_not_joint_Oracle_or_ordinary_policy=True)
 save(ROOT/'S216_targeted_build/ORACLE_COVERAGE_COMPARISON_V1.json',result)
 print('S216_READONLY_REAL_COVERAGE_AND_ORACLE_COMPARISON_READY',flush=True)
 for row in rows:print(row['population'],row['joint_Oracle'],row['conditional_fixed_Base_neighbours'],flush=True)
if __name__=='__main__':main()
