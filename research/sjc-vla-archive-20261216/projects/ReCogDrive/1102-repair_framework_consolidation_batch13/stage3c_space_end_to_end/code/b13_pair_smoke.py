"""Engineering-only real TRAIN triplet; independently checks official EC aggregation."""
from b13_common import *
import argparse,pickle,lzma
def prepare():
 environment('smoke_triplet','v2');check_code();import numpy as np,pandas as pd
 from nv2_common import scoring,sampling
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,create_scene_aggregators,compute_final_scores
 meta=read(NV/'resources/DATA.json');frame=pd.read_csv(NV/'summary/TRAIN/BASE_S0.csv',float_precision='round_trip');mapping=infer_start_adjacent_mapping(frame);following={v:k for k,v in mapping.items()};by={r['token']:r for r in meta['rows']};token=next(t for t in frame.sort_values('index')['token'] if t in mapping and t in following);names=[mapping[token],token,following[token]];sim,scorer,traffic=scoring();records=[];folder=RUN/'engineering/triplet_baselines'
 for name in names:
  case=by[name];i=case['global_index'];assert i in meta['indices']['TRAIN'];source=read(NV/f'results/TRAIN/case{i:06d}/COMPLETE.json');cache=pickle.load(lzma.open(source['cache'],'rb'));rr=[]
  for n in range(5):
   old=read(W/f'1010-il_baseline/results/official_il/navtrain/S{n}/records/{name}.json') if n==0 else None
   # TRAIN S1-S4 are from the current independent IL evaluation, when available.
   pred=IL/'predictions/TRAIN'/name/'COMPLETE.json'
   if pred.exists():d=read(pred);plan=np.load(d['artifact']['path'])['trajectories'][n]
   else:
    assert n==0,'Wait for ordinary IL prediction receipts, do not repeat its inference'
    plan=np.asarray(old['trajectory'],np.float32)
   value,states=pdm_score(cache,Trajectory(plan),sampling(),sim,scorer,traffic);r=value.iloc[0].to_dict();r.update(token=name,log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states,noise=n,index=i);rr.append(r)
  path=folder/'TRAIN'/name/'RAW.pkl';path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(pickle.dumps(rr));atomic(path.with_name('COMPLETE.json'),dict(raw=ref(path)),True);records.extend(rr)
 raw=pd.DataFrame(records);f=raw[raw.noise==0];enriched=compute_final_scores(create_scene_aggregators(infer_start_adjacent_mapping(f),f,sampling()));case=dict(by[token],population='TRAIN',cache=read(NV/f'results/TRAIN/case{by[token]["global_index"]:06d}/COMPLETE.json')['cache'],previous=names[0],following=names[2],baseline_ePDMS_S0=float(enriched.loc[enriched.token==token,'score'].iloc[0]*100),baseline_root=str(folder))
 from b13_v2_metric import initialize,score
 initialize();probe=np.asarray(read(W/f'1010-il_baseline/results/official_il/navtrain/S0/records/{token}.json')['trajectory'],np.float32);actual=score(dict(case=case,records=[dict(arm='Base',trajectory=probe)]))[0];assert abs(actual['conditional_ePDMS']-case['baseline_ePDMS_S0'])<1e-10 and abs(actual['population_marginal_scaled'])<1e-10
 # Alter the candidate, then compare both affected EC edges against official aggregation.
 shifted=probe.copy();shifted[:,1]+=.3;job=dict(case=case,records=[dict(arm='shift_test_only',trajectory=shifted)]);a=score(job)[0];cache=pickle.load(lzma.open(case['cache'],'rb'));v,states=pdm_score(cache,Trajectory(shifted),sampling(),sim,scorer,traffic);changed=f.copy();ix=changed.index[changed.token==token][0]
 for k,value in v.iloc[0].to_dict().items():changed.at[ix,k]=value
 changed.at[ix,'ego_simulated_states']=states
 result=compute_final_scores(create_scene_aggregators(infer_start_adjacent_mapping(changed),changed,sampling()));delta=float((result['score'].sum()-enriched['score'].sum())*100);assert abs(delta-a['population_marginal_scaled'])<1e-9,(delta,a)
 atomic(RUN/'engineering/TRIPLET.json',dict(status='PASS_B13_V2_CONDITIONAL_EC_GATE',time=stamp(),case=case,official_marginal=delta,local_marginal=a['population_marginal_scaled'],baseline=actual,engineering_only=True),True);print('B13_TRIPLET_EC_PASS',case['token'],delta,flush=True)
def optimize_smoke():
 environment('DSW_optimization');check_code();import concurrent.futures,multiprocessing
 from b13_il_model import Model
 from b13_v2_metric import initialize
 from b13_pair_worker import optimize
 case=read(RUN/'engineering/TRIPLET.json')['case']
 with concurrent.futures.ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:r=optimize(Model(),case,pool,RUN/'engineering/DSW_optimized'/case['token'])
 atomic(RUN/'engineering/DSW_OPTIMIZATION_GATE.json',dict(status='PASS_B13_IL_DSW_OPTIMIZATION',time=stamp(),result=r,engineering_only=True),True);print('B13_DSW_OPTIMIZATION_PASS',r,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','optimize']);a=p.parse_args();prepare() if a.action=='prepare' else optimize_smoke()
