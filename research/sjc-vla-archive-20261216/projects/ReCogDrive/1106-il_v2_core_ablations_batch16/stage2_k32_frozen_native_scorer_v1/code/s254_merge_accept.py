from s254_common import *
import numpy as np,resource

def boot(diff,sessions):
 names,inv=np.unique(sessions,return_inverse=True);counts=np.bincount(inv);sums=np.bincount(inv,weights=diff)
 draw=np.random.default_rng(2026111604).integers(0,len(names),(5000,len(names)))
 values=sums[draw].sum(1)/counts[draw].sum(1)
 return np.quantile(values,[.025,.975]).tolist()

def main():
 begin=time.monotonic();cpu=time.process_time();cfg,base,pred,e0=sources();sys.path.insert(0,str(B16/'frozen/train_v1'))
 from b13_v2_policy_math import compose
 meta=read(W/'1102-navsim_v2_epdms_evaluation/resources/DATA.json');proof=read(cfg['feedback']);terms=np.load(proof['arrays']['terms'],mmap_mode='r');edge=np.load(proof['arrays']['edge'],mmap_mode='r');previous=np.load(proof['previous'])
 ranks=[read(ROOT/'inference/formal'/f'rank{r:02d}/COMPLETE.json') for r in range(16)]
 assert len({d['physical_device'] for d in ranks})==16 and all(d['training_updates']==0 for d in ranks)
 rows=[]
 for pop,n in [('TRAIN',85813),('TUNE',17475),('TEST',12146)]:
  parts=[np.load(next(o['result']['path'] for o in d['outputs'] if o['population']==pop)) for d in ranks]
  idx=np.concatenate([p['indices'] for p in parts]);order=np.argsort(idx);idx=idx[order]
  assert len(idx)==n and np.array_equal(idx,np.asarray(meta['indices'][pop]))
  scores=np.concatenate([p['scores'] for p in parts])[order];logits=np.concatenate([p['component_logits'] for p in parts])[order];choice=scores.argmax(1)
  lookup={int(v):i for i,v in enumerate(idx)};prev=np.array([lookup.get(int(previous[v]),-1) for v in idx])
  t=np.array(terms[idx]);ed=np.array(edge[idx]);selected=compose(t,ed,prev,choice);Base=compose(t,ed,prev,np.zeros(n,np.int64))
  oldpath=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal/epoch4/evaluation'/pop/'COMPLETE.json';old=read(oldpath);oldarr=np.load(old['result']['path'])
  assert np.array_equal(oldarr['indices'],idx) and np.array_equal(oldarr['Base_per_noise'],Base)
  main_choice=oldarr['choice'];main_replay=compose(t,ed,prev,main_choice);assert np.max(abs(main_replay-oldarr['selected_per_noise']))<1e-10
  if pop=='TUNE':
   anchor=read(Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal/epoch0/evaluation/TUNE/COMPLETE.json');z=np.load(anchor['result']['path'])
   assert np.array_equal(choice,z['choice']) and np.max(abs(scores-z['scores']))<1e-5
   assert np.max(abs(selected-z['selected_per_noise']))<1e-10 and abs(selected.mean()-91.50982843373991)<1e-10
  groups=[];baseavg=Base.mean(1);gain=(selected-Base).mean(1)
  for label,mask in [('Base<70',baseavg<70),('70<=Base<90',(baseavg>=70)&(baseavg<90)),('Base>=90',baseavg>=90)]:
   groups.append(dict(group=label,scenes=int(mask.sum()),delta=float(gain[mask].mean()) if mask.any() else None,harmed=int(np.sum(gain[mask]<-1e-8)),improved=int(np.sum(gain[mask]>1e-8))))
  sessions=np.array([meta['rows'][int(i)]['session'] for i in idx]);versus_main=(selected-main_replay).mean(1)
  artifact=npz(ROOT/'evaluation'/pop/'RESULTS.npz',indices=idx,scores=scores,component_logits=logits,choice=choice,selected_per_noise=selected,Base_per_noise=Base)
  row=dict(population=pop,scenes=n,ePDMS=float(selected.mean()),Base_ePDMS=float(Base.mean()),main_ePDMS=float(main_replay.mean()),delta_Base=float((selected-Base).mean()),delta_main=float(versus_main.mean()),
    per_noise=selected.mean(0).tolist(),paired_session_95pct_vs_main=boot(versus_main,sessions),groups=groups,
    selected_nonBase=int(np.count_nonzero(choice)),selection_frequency=np.bincount(choice,minlength=33).tolist(),
    changed_from_F4=int(np.count_nonzero(choice!=main_choice)),result=artifact,exact_actual_selected_policy_EC=True,
    main_E4_policy_replay_max_error=float(abs(main_replay-oldarr['selected_per_noise']).max()),
    reused_main_library_Oracle=next(x for x in proof['rows'] if x['population']==pop))
  atomic(ROOT/'evaluation'/pop/'COMPLETE.json',dict(status='PASS_S254_FULL_ORDINARY_EVALUATION',time=stamp(),**row));rows.append(row)
 costs=[]
 for scope in ['real16','formal']:
  receipt=read(ROOT/'launches'/scope/'COMPLETE.json');costs.append(dict(scope=scope,**{k:receipt[k] for k in ['wall_seconds','allocated_GPU_hours','child_CPU_seconds','parent_CPU_seconds','peak_single_GPU_GiB']}))
 d=dict(status='PASS_S254_FROZEN_F_ZERO_NEW_TRAINING_COMPLETE',time=stamp(),rows=rows,E0=ref(e0),source_audit=ref(ROOT/'resources/SOURCES.json'),DSW=ref(ROOT/'inference/DSW/rank00/COMPLETE.json'),actual16=ref(ROOT/'resources/REAL16_ACCEPTANCE.json'),
  training_updates=0,new_training_GPU_hours=0,new_inference_costs=costs,aggregation_CPU_seconds=time.process_time()-cpu,aggregation_wall_seconds=time.monotonic()-begin,
  original_training_and_offline_assets_reused_not_free=True,not_retrained_A=True,one_training_seed_only=True,main_is_historical_highest_TEST_observation=True,
  comfort_semantics='native comfort in E0 versus task-adapted history_comfort in E4; true official ePDMS for both',
  no_navhard_or_HUGSIM_or_new_latency_measurement=True)
 atomic(ROOT/'acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json',d)
 print('S254_ALL_POPULATIONS_ACCEPTED',[(x['population'],x['ePDMS']) for x in rows],flush=True)
if __name__=='__main__':main()
