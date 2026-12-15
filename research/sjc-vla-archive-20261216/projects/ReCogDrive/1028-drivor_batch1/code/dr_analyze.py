from dr_common import *
def main():
 setup('analysis',2);import numpy as np
 r=read(ROOT/'runs/FORMAL/COMPLETE.json');d=read(B7/'manifests/DATA_V1.json');n=d['scenes'];ids=np.load(r['arrays']['INDICES']['path']);assert np.array_equal(ids,np.arange(n));p=np.load(r['arrays']['PLANS']['path'],mmap_mode='r');q=np.load(r['arrays']['PROXY']['path'],mmap_mode='r');sel=np.load(r['arrays']['SELECTED']['path']);assert np.array_equal(sel,q.argmax(-1))
 truth=np.full((n,64,7),np.nan,np.float64);seen=np.zeros(n,int);sources=[];exact=[]
 for pop in ['TEST','FULL_TRAIN']:
  for s in range(4):
   f=ROOT/'scores/FORMAL'/pop/f'{s:02d}/COMPLETE.json';c=read(f);assert c['status']=='PASS_DR1_ALL64_SCORING';sources.append(ref(f));exact+=c['exact_checks']
   for chunk in c['chunks']:
    assert sha(chunk['path'])==chunk['sha256']
    with np.load(chunk['path']) as z:truth[z['indices']]=z['components'];seen[z['indices']]+=1
 assert (seen==1).all() and np.isfinite(truth).all();assert all(v['error']<1e-8 for v in exact)
 truthref=npy(ROOT/'analysis/COMPONENTS.npy',truth);scores=truth[:,:,0]*100;egos=np.load(B8/'cache/metadata/EGO.npy',mmap_mode='r');nav=np.argmax(egos[:,-3:],axis=-1);out={}
 def distribution(weights):
  count=np.asarray(weights,np.float64);freq=count/count.sum();nz=freq>0;order=np.argsort(-freq,kind='stable');return dict(counts=count.tolist(),frequencies=freq.tolist(),used=int(nz.sum()),never_selected=np.flatnonzero(~nz).tolist(),order=order.tolist(),top_coverage={str(k):float(freq[order[:k]].sum()) for k in [1,4,8,16,32,64]},effective_entropy=float(np.exp(-(freq[nz]*np.log(freq[nz])).sum())),effective_inverse_HHI=float(1/np.square(freq).sum()))
 for pop,ix in dict(TRAIN=d['indices']['TRAIN'],TUNE=d['indices']['TUNE'],FULL_TRAIN=d['indices']['TRAIN']+d['indices']['TUNE'],TEST=d['indices']['TEST']).items():
  ii=np.array(ix);s=scores[ii];c=sel[ii];best=s.max(-1);tie=np.abs(s-best[:,None])<=1e-6;cnt=tie.sum(-1);fraction=tie/cnt[:,None];first=s.argmax(-1);unique=cnt==1;near=(best[:,None]-s)<=.1;selected=s[np.arange(len(ii)),c];conf=np.zeros((64,64));
  for k in range(64):conf[k]=fraction[c==k].sum(0)
  confref=save_npz(ROOT/'analysis'/f'{pop}_MATRIX.npz',actual_to_fractional_oracle=conf,indices=ii,selected=c,oracle_first=first,oracle_tie_count=cnt)
  styles=[];plans=np.asarray(p[ii]);path=np.linalg.norm(np.diff(np.concatenate([np.zeros((len(ii),64,1,2)),plans[...,:2]],axis=2),axis=2),axis=-1).sum(-1);heading=plans[:,:,-1,2];lateral=plans[:,:,-1,1];longitudinal=plans[:,:,-1,0];second=np.sort(s,axis=1)[:,-2];contribution=np.zeros(64)
  for k in range(64):contribution[k]=np.maximum(best-second,0)[unique&(first==k)].sum()/len(ii)
  bynav={}
  for nc in np.unique(nav[ii]):
   mask=nav[ii]==nc;bnav=fraction[mask].sum(0);bynav[str(int(nc))]=dict(scenes=int(mask.sum()),actual=distribution(np.bincount(c[mask],minlength=64)),oracle_fractional=distribution(bnav),trajectory_mean_by_id=dict(path_m=path[mask].mean(0).tolist(),end_lateral_m=lateral[mask].mean(0).tolist(),end_heading_rad=heading[mask].mean(0).tolist()))
  for k in range(64):styles.append(dict(id=k,PDMS=float(s[:,k].mean()),selected_count=int((c==k).sum()),oracle_first_count=int((first==k).sum()),oracle_participation=int(tie[:,k].sum()),oracle_fractional_count=float(fraction[:,k].sum()),unique_best_count=int((unique&(first==k)).sum()),exclusive_oracle_contribution=float(contribution[k]),path_mean_m=float(path[:,k].mean()),path_median_m=float(np.median(path[:,k])),lateral_mean_m=float(lateral[:,k].mean()),lateral_median_m=float(np.median(lateral[:,k])),end_heading_mean_rad=float(heading[:,k].mean()),longitude_mean_m=float(longitudinal[:,k].mean())))
  value=dict(scenes=len(ii),sessions=len(set(d['sessions'][i] for i in ii)),actual_PDMS=float(selected.mean()),oracle_PDMS=float(best.mean()),regret=float((best-selected).mean()),uniform_candidate_PDMS=float(s.mean()),best_fixed_candidate_id=int(s.mean(0).argmax()),best_fixed_candidate_PDMS=float(s.mean(0).max()),actual=distribution(np.bincount(c,minlength=64)),oracle_first=distribution(np.bincount(first,minlength=64)),oracle_fractional=distribution(fraction.sum(0)),oracle_participation=distribution(tie.sum(0)),unique_best=distribution(np.bincount(first[unique],minlength=64)),tie_counts={str(k):int((cnt==k).sum()) for k in np.unique(cnt)},multiple_best_fraction=float((cnt>1).mean()),tie_count_median=float(np.median(cnt)),tie_count_mean=float(cnt.mean()),near_best_count_mean=float(near.sum(-1).mean()),near_best_point1_fractional=distribution((near/near.sum(-1)[:,None]).sum(0)),selected_is_best=float(tie[np.arange(len(ii)),c].mean()),oracle_margin_second_mean=float((best-second).mean()),candidates=styles,navigation=bynav,matrix=confref)
  out[pop]=value;print(pop,'PDMS',value['actual_PDMS'],'oracle',value['oracle_PDMS'],'actual_used',value['actual']['used'],'oracle_used',value['oracle_fractional']['used'],'top8',value['actual']['top_coverage']['8'],'ties',value['multiple_best_fraction'],flush=True)
 atomic(ROOT/'analysis/COMPLETE.json',dict(status='COMPLETE_DR1_DISTRIBUTION',time=stamp(),populations=out,truth=truthref,source=ref(__file__),inference=ref(ROOT/'runs/FORMAL/COMPLETE.json'),score_sources=sources,exact_checks=exact,oracle_tie_tolerance_PDMS=1e-6,near_optimal_tolerance_PDMS=.1,query_slots_not_assumed_semantic_experts=True),True)
if __name__=='__main__':main()
