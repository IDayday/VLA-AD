from b13_common import *
from b13_il_fullspace_control import FEEDBACK_BASE as BASE,CONTROL_LIBRARY
from b13_il_full384_feedback import DOSES,root
import argparse,concurrent.futures
def ec_table(now,past,gap):
 import numpy as np
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
 assert 0<gap<.55;overlap=round(gap/.1);current=now.transpose(0,2,1,3,4);previous=past.transpose(0,2,1,3,4);l,s,k,t,d=current.shape;shape=(l,s,k,k,t-overlap,d)
 x=np.broadcast_to(current[:,:,:,None,:-overlap],shape).reshape(-1,t-overlap,d);y=np.broadcast_to(previous[:,:,None,:,overlap:],shape).reshape(-1,t-overlap,d);return ego_is_two_frame_extended_comfort(x,y,np.arange(t-overlap)*.1).reshape(l,s,k,k).astype(np.uint8)


def merge(a):
 environment(f'IL_full_feedback_merge/K{a.K}','v2');check_code();import numpy as np
 from b13_v2_policy_math import compose,oracle
 meta=read(NV/'resources/DATA.json');manifest=read(BASE/'CASES.json');cases=manifest['cases'];k=a.K+1;folder=BASE/f'K{a.K}/merged/v1';folder.mkdir(parents=True,exist_ok=False);N=len(cases);teacherids=np.array(manifest['teacher32']);tw={int(i):j for j,i in enumerate(teacherids)}
 arrays={};shapes=dict(delta=(N,k,384),trajectories=(N,k,5,8,3),components=(N,k,5,6),terms=(N,k,5,3),conditional_marginal=(N,k,5),conditional_own=(N,k,5),edge=(N,5,k,k))
 teachers=[]
 for l in range(len(DOSES)):
  p=folder/f'L{l}';p.mkdir();one={}
  for name,shape in shapes.items():one[name]=np.lib.format.open_memmap(p/(name+'.npy'),mode='w+',dtype=np.uint8 if name=='edge' else np.float32 if name in ['delta','trajectories'] else np.float64,shape=shape)
  arrays[l]=one;teachers.append(np.empty((len(teacherids),k,8,3),np.float32))
 bytoken={c['token']:i for i,c in enumerate(cases)};prev=np.array([bytoken[c['previous']] if c['previous'] else -1 for c in cases],np.int64);assert all(p<0 or cases[p]['population']==cases[i]['population'] for i,p in enumerate(prev));np.save(folder/'previous.npy',prev)
 def load(i):
  c=cases[i];d=read(root(a.K,'formal')/'cases'/c['token']/'COMPLETE.json');z=np.load(d['arrays']['path']);current=z['states'];edge=np.zeros((len(DOSES),5,k,k),np.uint8)
  if prev[i]>=0:
   p=read(root(a.K,'formal')/'cases'/cases[prev[i]]['token']/'COMPLETE.json');past=np.load(p['arrays']['path'])['states'];edge=ec_table(current,past,d['start_time']-p['start_time'])
  out={name:z[name] for name in shapes if name!='edge'};out['edge']=edge
  if i in tw:out['teacher_final']=z['teacher_final']
  z.close();return i,out
 # Bound outstanding results; executor.map otherwise retains the entire population.
 with concurrent.futures.ThreadPoolExecutor(16) as pool:
  pending={pool.submit(load,i):i for i in range(min(32,N))};nextindex=len(pending);done=0
  while pending:
   finished,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
   for future in finished:
    pending.pop(future);i,out=future.result()
    for l in range(len(DOSES)):
     for name in shapes:arrays[l][name][i]=out[name][l]
     if i in tw:teachers[l][tw[i]]=out['teacher_final'][l]
    done+=1
    if nextindex<N:pending[pool.submit(load,nextindex)]=nextindex;nextindex+=1
   if done%2000<32:atomic(folder/'LIVE.json',dict(time=stamp(),done=done,total=N,K=a.K))
 for l,dose in enumerate(DOSES):
  one=arrays[l]
  for array in one.values():array.flush()
  assert np.isfinite(one['components']).all();assert np.all((one['components']>=-1e-8)&(one['components']<=1+1e-8));teacher=npz(folder/f'L{l}/TEACHER32.npz',indices=teacherids,final_states=teachers[l]);rows=[]
  for pop in ['TRAIN','TUNE','TEST']:
   ids=np.array(meta['indices'][pop]);lookup={int(i):j for j,i in enumerate(ids)};previous=np.array([lookup.get(int(prev[i]),-1) for i in ids]);terms=np.array(one['terms'][ids]);edge=np.array(one['edge'][ids]);base=compose(terms,edge,previous,np.zeros(len(ids),np.int64));expected=np.array([cases[i]['base_own'] for i in ids]);error=float(abs(base-expected).max());assert error<1e-8,(a.K,dose,pop,error);choice,values=oracle(terms,edge,previous);policy=npz(folder/f'L{l}/{pop}_ORACLE.npz',indices=ids,choice=choice,selected_ePDMS=values,Base_ePDMS=base);rows.append(dict(population=pop,scenes=len(ids),Base_ePDMS=float(base.mean()),Oracle_ePDMS=float(values.mean()),delta=float((values-base).mean()),fixed_scene_choice_S0_S4=True,result=policy,not_an_ordinary_result=True))
  result={name:str(folder/f'L{l}'/(name+'.npy')) for name in shapes};atomic(folder/f'L{l}/COMPLETE.json',dict(status='COMPLETE_B13_IL_FULL_POLICY_LIBRARY',time=stamp(),K=a.K,dose=dose,scenes=N,arrays=result,previous=str(folder/'previous.npy'),teacher_final=teacher,rows=rows,source_library=ref(CONTROL_LIBRARY),official_mixed_policy_gate=ref(BASE/'MIXED_POLICY_GATE.json')),True)
 atomic(BASE/f'K{a.K}/MERGED.json',dict(status='COMPLETE_SUPPLEMENT_IL_SINGLE_DOSE_POLICY_CACHE',time=stamp(),K=a.K,doses=[ref(folder/f'L{l}/COMPLETE.json') for l in range(len(DOSES))]),True)


def mixed_gate(a):
 environment('IL_new_candidates_policy_gate','v2');check_code();import numpy as np,pandas as pd
 from b13_v2_metric import raw,final,ec
 from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
 from b13_v2_policy_math import compose
 m=read(BASE/'CASES.json');ids=m['teacher32'][:64];cases=[m['cases'][i] for i in ids];where={c['token']:i for i,c in enumerate(cases)};saved=[read(root(a.K,'real16')/'cases'/c['token']/'COMPLETE.json') for c in cases];packs=[np.load(d['arrays']['path']) for d in saved];rng=np.random.default_rng(2026111329);errors=[]
 for l in range(len(DOSES)):
  choices=rng.integers(0,a.K+1,len(ids));selected=[]
  for i,(c,d,z) in enumerate(zip(cases,saved,packs)):
   r=[]
   for n in range(5):r.append(dict(ego_simulated_states=z['states'][l,choices[i],n],weighted_metrics=z['weighted_metrics'][l,choices[i],n].copy(),weighted_metrics_array=z['weighted_weights'][l,choices[i],n].copy(),multiplicative_metrics_prod=float(z['multiplicative'][l,choices[i],n]),start_time=d['start_time']))
   selected.append(r)
  for n in range(5):
   direct=[];via_terms=[]
   for i,c in enumerate(cases):
    p=selected[where[c['previous']]][n] if c['previous'] in where else raw(c['population'],c['previous'])[n] if c['previous'] else None;extended=ec(selected[i][n],p) if p else float('nan');direct.append(dict(selected[i][n],two_frame_extended_comfort=extended));t=packs[i]['terms'][l,choices[i],n];via_terms.append(t[2] if p is None else t[0]+extended*(t[1]-t[0]))
   official=compute_final_scores(pd.DataFrame(direct))['score'].to_numpy()*100;error=float(abs(official-np.array(via_terms)).max());assert error<1e-8;errors.append(error)
 # Independent vectorized edge helper versus official scalar EC for adjacent pairs.
 edge_errors=[]
 for i,c in enumerate(cases):
  if not c['previous']:continue
  current=packs[i]['states'];p=where.get(c['previous'])
  if p is None:
   records=raw(c['population'],c['previous']);past=np.stack([r['ego_simulated_states'] for r in records])[None,None].repeat(len(DOSES),0).repeat(a.K+1,1);gap=saved[i]['start_time']-records[0]['start_time']
  else:past=packs[p]['states'];gap=saved[i]['start_time']-saved[p]['start_time']
  matrix=ec_table(current,past,gap)
  for l in range(len(DOSES)):
   for n in range(5):
    for k in [0,a.K]:
     expected=ec(dict(start_time=saved[i]['start_time'],ego_simulated_states=current[l,k,n]),dict(start_time=saved[i]['start_time']-gap,ego_simulated_states=past[l,0,n]));assert matrix[l,n,k,0]==expected;edge_errors.append(float(abs(matrix[l,n,k,0]-expected)))
  if len(edge_errors)>=30:break
 assert edge_errors
 atomic(BASE/'MIXED_POLICY_GATE.json',dict(status='PASS_B13_IL_NEW_CANDIDATES_OFFICIAL_MIXED_POLICY',time=stamp(),K=a.K,scenes=len(ids),single_dose=True,five_noises=True,maximum_score_error=max(errors),maximum_vectorized_edge_error=max(edge_errors),float64_world_states=True,not_ordinary_performance=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['merge','mixed_gate']);p.add_argument('--K',type=int,default=10);a=p.parse_args();merge(a) if a.action=='merge' else mixed_gate(a)
