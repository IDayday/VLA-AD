"""Exact fixed-scene policy evaluation and chain Oracle for official v2 cross-frame EC."""
from b13_common import *
def compose(terms,edge,previous,choice):
 import numpy as np
 # terms[N,K,S,3] contains official final() at EC=0,1,NaN. No float32 world transform.
 terms=np.asarray(terms,np.float64);edge=np.asarray(edge,np.float64);previous=np.asarray(previous,np.int64);choice=np.asarray(choice,np.int64);n,k,s,_=terms.shape;assert terms.shape[-1]==3 and edge.shape==(n,s,k,k) and previous.shape==choice.shape==(n,)
 selected=terms[np.arange(n),choice];out=selected[:,:,2].copy()
 for i,p in enumerate(previous):
  if p>=0:
   ec=edge[i,:,choice[i],choice[p]];assert np.isfinite(ec).all() and np.isin(ec,[0.,1.]).all();out[i]=selected[i,:,0]+ec*(selected[i,:,1]-selected[i,:,0])
 assert np.isfinite(out).all();return out
def oracle(terms,edge,previous):
 import numpy as np
 terms=np.asarray(terms,np.float64);edge=np.asarray(edge,np.float64);previous=np.asarray(previous,np.int64);n,k,s,_=terms.shape;following={}
 for i,p in enumerate(previous):
  if p>=0:assert int(p) not in following;following[int(p)]=i
 roots=np.flatnonzero(previous<0);seen=set();choice=np.full(n,-1,np.int64)
 for root in roots:
  chain=[];j=int(root)
  while True:
   assert j not in seen;seen.add(j);chain.append(j)
   if j not in following:break
   j=following[j]
  value=terms[chain[0],:,:,2].mean(1);backs=[]
  for j in chain[1:]:
   costs=(terms[j,:,:,0].T[:,:,None]+edge[j]*(terms[j,:,:,1]-terms[j,:,:,0]).T[:,:,None]).mean(0);candidate=costs+value[None];backs.append(candidate.argmax(1));value=candidate.max(1)
  chosen=int(value.argmax());choice[chain[-1]]=chosen
  for j,back in zip(reversed(chain[:-1]),reversed(backs)):chosen=int(back[chosen]);choice[j]=chosen
 assert len(seen)==n and (choice>=0).all();return choice,compose(terms,edge,previous,choice)
def selftest():
 import numpy as np,itertools
 rng=np.random.default_rng(20261113);maxerr=0
 for _ in range(50):
  n=4;k=3;s=5;terms=rng.uniform(0,100,(n,k,s,3));edge=rng.integers(0,2,(n,s,k,k));previous=np.array([-1,0,1,2]);choice,score=oracle(terms,edge,previous);brute=max(float(compose(terms,edge,previous,np.array(c)).sum()) for c in itertools.product(range(k),repeat=n));error=abs(float(score.sum())-brute);assert error<1e-8;maxerr=max(maxerr,error)
 atomic(RUN/'engineering/COUPLED_POLICY_DP_MATH_GATE.json',dict(status='PASS_B13_V2_POLICY_DP_BRUTE_FORCE',time=stamp(),random_graphs=50,candidates=3,scenes_per_graph=4,noises=5,maximum_error=maxerr,only_math_not_official_score_gate=True),True)
def official_gate():
 environment('v2_policy_official_gate','v2');check_code();import numpy as np,pandas as pd
 from b13_v2_metric import ec,final,raw
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
 audit=read(IL/'summary/TRAIN/COMPLETE.json');row=next(r for r in audit['rows'] if r['noise']==0);frame=pd.read_csv(row['CSV']['path'],float_precision='round_trip');mapping=infer_start_adjacent_mapping(frame);following={p:i for i,p in mapping.items()};assert len(following)==len(mapping);roots=sorted(set(frame['token'])-set(mapping));chain=None
 for root in roots:
  candidate=[root]
  while candidate[-1] in following and len(candidate)<4:candidate.append(following[candidate[-1]])
  if len(candidate)==4:chain=candidate;break
 assert chain is not None;terms=np.zeros((4,2,5,3),np.float64);edge=np.zeros((4,5,2,2),np.float64);previous=np.array([-1,0,1,2]);reference=np.zeros((4,5));recordsets=[raw('TRAIN',t) for t in chain]
 for i,records in enumerate(recordsets):
  for n,r in enumerate(records):
   assert r['ego_simulated_states'].dtype==np.float64
   for k in range(2):terms[i,k,n]=[final(r,0.),final(r,1.),final(r,float('nan'))]
   extended=ec(r,recordsets[i-1][n]) if i else float('nan');reference[i,n]=final(r,extended)
   if i:edge[i,n,:,:]=extended
 _,values=oracle(terms,edge,previous);assert np.max(abs(values-reference))<1e-10
 # Compare each noise to the independently accepted official population CSV, not just the same helper.
 errors=[]
 for n in range(5):
  rr=next(r for r in audit['rows'] if r['noise']==n);df=pd.read_csv(rr['CSV']['path'],float_precision='round_trip').set_index('token');expected=df.loc[chain,'score'].to_numpy()*100;error=float(np.max(abs(values[:,n]-expected)));assert error<1e-8;errors.append(error)
 atomic(RUN/'engineering/COUPLED_POLICY_OFFICIAL_GATE.json',dict(status='PASS_B13_V2_COUPLED_POLICY_OFFICIAL_PARITY',time=stamp(),chain=chain,candidates=2,identical_Base_candidates=True,noises=5,maximum_errors=errors,float64_world_states=True,not_a_new_IL_baseline_evaluation=True),True);print('COUPLED_POLICY_OFFICIAL_GATE_PASS',errors,flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('action',choices=['selftest','official_gate']);a=p.parse_args();{'selftest':selftest,'official_gate':official_gate}[a.action]()
