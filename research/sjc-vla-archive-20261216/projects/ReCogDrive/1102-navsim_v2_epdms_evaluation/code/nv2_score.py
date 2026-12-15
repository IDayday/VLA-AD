from nv2_common import *
import argparse,pickle,lzma,concurrent.futures,multiprocessing,traceback,functools

@functools.lru_cache(maxsize=2)
def log_frames(path):return retry(lambda:pickle.load(open(path,'rb')))

def initialize():
 setup('metric_worker/'+str(os.getpid()));import navsim
 assert Path(navsim.__file__).resolve().is_relative_to(V2)
 global SIM,SCORER,TRAFFIC,PROCESSOR,CHOICES
 from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
 import numpy as np
 SIM,SCORER,TRAFFIC=scoring();PROCESSOR=MetricCacheProcessor(str(ROOT/'metric_cache_v2'),False,sampling())
 z=np.load(ROOT/'choices/formal/SCORES.npz');CHOICES=z['choice'];assert np.array_equal(z['indices'],np.arange(115434))

def process_log(job):
 import numpy as np
 from navsim.common.dataclasses import Scene,SensorConfig,Trajectory
 from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
 from navsim.evaluate.pdm_score import pdm_score
 from nv2_assets import tracks
 if all((ROOT/'results'/r['population']/f'case{r["index"]:06d}'/'COMPLETE.json').exists() for r in job['rows']):
  return [dict(index=r['index'],token=r['token'],path=str(ROOT/'results'/r['population']/f'case{r["index"]:06d}'/'COMPLETE.json')) for r in job['rows']]
 frames=log_frames(job['log']);done=[]
 for row in job['rows']:
  if os.getenv('NV2_CASE_TRACE'):
   atomic(ROOT/'case_trace'/os.getenv('RECOG_POOL_TASK','DSW')/(str(os.getpid())+'.json'),dict(time=stamp(),index=row['index'],token=row['token'],stage='before_scene'))
  i=row['index'];folder=ROOT/'results'/row['population']/f'case{i:06d}';receipt=folder/'COMPLETE.json'
  if receipt.exists():done.append(read(receipt));continue
  folder.mkdir(parents=True,exist_ok=True);f=row['frame_index'];assert frames[f]['token']==row['token'];scene=Scene.from_scene_dict_list(frames[f-3:f+11],None,num_history_frames=4,num_future_frames=10,sensor_config=SensorConfig.build_no_sensors());scenario=NavSimScenario(scene,'/mnt/data/navsim/maps','nuplan-maps-v1.0');cachefile=PROCESSOR._build_file_path(scenario)
  if cachefile.exists():cache=retry(lambda:pickle.load(lzma.open(cachefile,'rb')))
  else:
   cache=PROCESSOR.compute_metric_cache(scenario);cachefile.parent.mkdir(parents=True,exist_ok=True);blob=lzma.compress(pickle.dumps(cache,protocol=pickle.HIGHEST_PROTOCOL),preset=0);tmp=cachefile.with_suffix('.'+uuid.uuid4().hex+'.tmp');retry(lambda:tmp.write_bytes(blob));retry(lambda:os.replace(tmp,cachefile))
  if os.getenv('NV2_CASE_TRACE'):atomic(ROOT/'case_trace'/os.getenv('RECOG_POOL_TASK','DSW')/(str(os.getpid())+'.json'),dict(time=stamp(),index=i,token=row['token'],stage='cache_ready'))
  base,selected=tracks(row,int(CHOICES[i]));assert base.shape==selected.shape==(5,8,3);records=[]
  for mode,plans in [('BASE',base),('BEST_FRONT',selected)]:
   for noise,plan in enumerate(plans):
    value,states=pdm_score(cache,Trajectory(plan),sampling(),SIM,SCORER,TRAFFIC);assert np.isfinite(value['pdm_score'].to_numpy()).all() and np.isfinite(states).all();d=value.iloc[0].to_dict();d.update(token=row['token'],log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states,mode=mode,noise=noise,index=i,choice=0 if mode=='BASE' else int(CHOICES[i]));records.append(d)
  if os.getenv('NV2_CASE_TRACE'):atomic(ROOT/'case_trace'/os.getenv('RECOG_POOL_TASK','DSW')/(str(os.getpid())+'.json'),dict(time=stamp(),index=i,token=row['token'],stage='scoring_done'))
  target=folder/'RAW.pkl';tmp=target.with_suffix('.tmp');retry(lambda:tmp.write_bytes(pickle.dumps(records,protocol=pickle.HIGHEST_PROTOCOL)));os.replace(tmp,target)
  trajectory_file=folder/'TRAJECTORIES.npz'
  if trajectory_file.exists():
   prior=np.load(trajectory_file);assert np.array_equal(prior['base'],base) and np.array_equal(prior['selected'],selected) and int(prior['choice'])==int(CHOICES[i])
  else:
   with trajectory_file.open('xb') as f:np.savez(f,base=base,selected=selected,choice=CHOICES[i])
  d=dict(status='COMPLETE_NV2_REAL_SCENE',time=stamp(),index=i,token=row['token'],records=len(records),raw=ref(target),cache=str(cachefile));atomic(receipt,d,True);done.append(d)
 return [dict(index=d['index'],token=d['token'],path=str(ROOT/'results'/job['rows'][0]['population']/f'case{d["index"]:06d}'/'COMPLETE.json')) for d in done]

def worker(a):
 setup('metric_pool/'+a.population+'/'+a.scope+'/'+str(a.shard));check_code();jobs=read(ROOT/'resources'/f'{a.population}_LOGS.json')['jobs'][a.shard::a.shards];out=ROOT/'workers'/a.population/a.scope/f'shard{a.shard:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 if a.trace:os.environ['NV2_CASE_TRACE']='1'
 if a.limit:jobs=[dict(j,rows=j['rows'][:a.limit]) for j in jobs[:a.limit]]
 else:jobs=[dict(j,rows=j['rows'][st:st+16]) for j in jobs for st in range(0,len(j['rows']),16)]
 start=time.monotonic();parts=[]
 for attempt in range(3):
  parts=[]
  try:
   with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
    futures=[pool.submit(process_log,j) for j in jobs]
    for future in concurrent.futures.as_completed(futures):
     try:returned=future.result()
     except BaseException as error:
      atomic(out/f'FUTURE_ERROR_{attempt}.json',dict(time=stamp(),error=repr(error),traceback=traceback.format_exc(),processes=[dict(pid=p.pid,exitcode=p.exitcode) for p in (pool._processes or {}).values()]))
      raise
     parts+=returned;atomic(out/'LIVE.json',dict(time=stamp(),done=len(parts),total=sum(len(j['rows']) for j in jobs),seconds=time.monotonic()-start,attempt=attempt))
   break
  except Exception as error:
   transient=isinstance(error,concurrent.futures.process.BrokenProcessPool) or any(s in str(error).lower() for s in ['disk i/o error','stale file handle','input/output error'])
   atomic(out/f'ATTEMPT{attempt}_ERROR.json',dict(time=stamp(),error=repr(error),traceback=traceback.format_exc(),resume_from_per_scene_receipts=True))
   if not transient or attempt==2:raise
   time.sleep(3*(attempt+1))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_EPDMS_SHARD',time=stamp(),population=a.population,scenes=len(parts),parts=parts,engineering_only=bool(a.limit)),True);print('NV2_SHARD_DONE',a.population,a.shard,len(parts),flush=True)

def merge(a):
 setup('merge/'+a.population);check_code();import numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,create_scene_aggregators,compute_final_scores
 ids=sorted(read(ROOT/'resources/DATA.json')['indices'][a.population]);records=[]
 for i in ids:
  folder=ROOT/'results'/a.population/f'case{i:06d}';d=read(folder/'COMPLETE.json');assert d['index']==i and d['records']==10 and sha(d['raw']['path'])==d['raw']['sha256'];records+=retry(lambda:pickle.load(open(d['raw']['path'],'rb')))
 df=pd.DataFrame(records);out=ROOT/'summary'/a.population;out.mkdir(parents=True,exist_ok=True);summary=[];values=[]
 for mode in ['BASE','BEST_FRONT']:
  ss=[]
  for noise in range(5):
   raw=df[(df['mode']==mode)&(df['noise']==noise)].copy();assert len(raw)==len(ids) and len(raw['token'].unique())==len(ids);mapping=infer_start_adjacent_mapping(raw)
   if a.fast_ec:
    assert read(ROOT/'resources/FAST_EC_GATE.json')['status']=='PASS_NV2_BATCHED_EC_FULL_TEST_PARITY'
    from nv2_fast_ec import aggregate
    enriched=aggregate(mapping,raw,sampling())
   else:enriched=create_scene_aggregators(mapping,raw,sampling())
   final=compute_final_scores(enriched);assert np.isfinite(final['score']).all();final=final.sort_values('index');assert np.array_equal(final['index'],ids);path=out/f'{mode}_S{noise}.csv';final.to_csv(path,index=False);ss.append(final['score'].to_numpy()*100);summary.append(dict(mode=mode,noise=noise,scenes=len(final),ePDMS=float(final['score'].mean()*100),EC_available=int(final['two_frame_extended_comfort'].notna().sum()),CSV=ref(path)))
  values.append(np.array(ss))
 values=np.array(values);path=out/'SCORES.npz'
 with path.open('xb') as f:np.savez(f,indices=ids,ePDMS=values,modes=['BASE','BEST_FRONT'])
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_SINGLE_STAGE_POPULATION',time=stamp(),population=a.population,scenes=len(ids),rows=summary,mean5=dict(BASE=float(values[0].mean()),BEST_FRONT=float(values[1].mean()),delta=float((values[1]-values[0]).mean())),official_aggregation_across_all_shards=True,result=ref(path)),True);print('NV2_POPULATION_DONE',a.population,values.mean((1,2)).tolist(),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge']);p.add_argument('--population',default='TEST',choices=['TEST','TRAIN','TUNE']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=12);p.add_argument('--workers',type=int,default=32);p.add_argument('--limit',type=int,default=0);p.add_argument('--trace',action='store_true');p.add_argument('--scope',default='formal');p.add_argument('--fast-ec',action='store_true');a=p.parse_args();worker(a) if a.action=='worker' else merge(a)
