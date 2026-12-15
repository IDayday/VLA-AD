"""Population bands and paired-session uncertainty from existing full behaviour, no new inference."""
from b13_common import *
import argparse,concurrent.futures
def main(a):
 check_code();import numpy as np
 base=ROOT/'stage3_ablations'/a.control;accepted=read(base/'ACCEPTANCE.json');ready=read(base/'READY.json');names=[r['name'] for r in ready['rows']];meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');summary=[];contrast=[]
 for pop in ['TUNE','TEST']:
  ids=np.array(meta['indices'][pop])
  def load(i):
   source=read(base/f'formal/cases/{i:06d}/COMPLETE.json')
   with np.load(source['arrays']['path']) as z:return np.array(z['components'][...,0].mean(2)*100,np.float64)
  with concurrent.futures.ThreadPoolExecutor(24) as pool:means=np.stack(list(pool.map(load,ids.tolist())))
  assert means.shape==(len(ids),len(names),9);assert np.allclose(means[:,:,0],means[:,0:1,0],rtol=0,atol=1e-10);baseline=means[:,0,0];best=means.max(2);anchor=best[:,0];sessions=np.asarray(meta['sessions'])[ids];unique,inv=np.unique(sessions,return_inverse=True);counts=np.bincount(inv);rng=np.random.default_rng(2026111349);boot=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),4000);den=boot@counts
  for j,name in enumerate(names):
   observed=next(r for r in accepted['rows'] if r['population']==pop and r['name']==name);assert abs(float(best[:,j].mean())-observed['Oracle_PDMS'])<1e-9;diff=anchor-best[:,j];sums=np.bincount(inv,weights=diff);samples=(boot@sums)/den
   if j:contrast.append(dict(population=pop,reference=names[0],other=name,reference_minus_other_Oracle=float(diff.mean()),session_bootstrap_95CI=np.quantile(samples,[.025,.975]).tolist(),sessions=len(unique),descriptive_no_multiple_testing_correction=True))
   for label,mask in [('all',np.ones(len(ids),bool)),('Base_lt70',baseline<70),('Base_70to90',(baseline>=70)&(baseline<=90)),('Base_gt90',baseline>90)]:
    if not mask.any():continue
    forced=means[mask,j,1:];b=baseline[mask,None];summary.append(dict(population=pop,method=name,group=label,scenes=int(mask.sum()),Base_PDMS=float(b.mean()),Oracle_PDMS=float(best[mask,j].mean()),Oracle_delta=float((best[mask,j]-baseline[mask]).mean()),forced_mean_expert_delta=float((forced-b).mean()),forced_negative_pair_fraction=float((forced<b-1e-8).mean()),mean_loss_on_negative_pairs=float((b-forced)[forced<b-1e-8].mean()) if (forced<b-1e-8).any() else 0.))
  npz(base/f'{pop}_MEAN5_RESPONSE.npz',indices=ids,mean5_PDMS=means)
 atomic(base/'BEHAVIOR_STATISTICS.json',dict(status='PASS_B13_FULL_BEHAVIOR_BANDS_AND_SESSION_CONTRAST',time=stamp(),control=a.control,source=ref(base/'ACCEPTANCE.json'),rows=summary,contrasts=contrast,only_existing_actual_behavior=True,all_results_are_offline_Oracle_or_forced_policy=True,does_not_establish_online_routing_gain=True,bootstrap_unit='collection session; natural scene-weighted mean',not_training_seed_uncertainty=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--control',choices=['PAIRING_CONTROL','GROUPING_CONTROL'],required=True);main(p.parse_args())
