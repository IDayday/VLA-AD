"""Official reactive two-stage scoring; aggregation only after all mappings are present."""
from nv2_common import *
import argparse,pickle,lzma,concurrent.futures,multiprocessing,traceback

def initialize():
 setup('navhard_metric/'+str(os.getpid()))
 global SIM,SCORER,TRAFFIC,PROCESSOR
 from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
 from omegaconf import OmegaConf
 from hydra.utils import instantiate
 SIM,SCORER,_=scoring();cfg=OmegaConf.load(V2/'navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml');TRAFFIC=instantiate(cfg.reactive,sampling());PROCESSOR=MetricCacheProcessor(str(ROOT/'metric_cache_navhard_v2'),False,sampling())

def process_case(case):
 import numpy as np
 from navsim.common.dataclasses import Scene,SensorConfig,Trajectory
 from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
 from navsim.evaluate.pdm_score import pdm_score
 from nuplan.common.actor_state.state_representation import StateSE2
 from nuplan.common.geometry.convert import relative_to_absolute_poses
 folder=ROOT/'navhard/scores'/case['token'];done=folder/'COMPLETE.json'
 if done.exists():return read(done)
 prediction=read(ROOT/'navhard/predictions'/case['token']/'COMPLETE.json');z=np.load(prediction['artifact']['path']);assert sha(prediction['artifact']['path'])==prediction['artifact']['sha256']
 if case['synthetic']:scene=Scene.load_from_disk(Path(case['scene_pickle']),None,SensorConfig.build_no_sensors())
 else:
  raw=retry(lambda:pickle.load(open(case['raw_path'],'rb')));f=case['frame_index'];scene=Scene.from_scene_dict_list(raw[f-3:f+9],None,4,8,SensorConfig.build_no_sensors())
 assert scene.scene_metadata.initial_token==case['token'];scenario=NavSimScenario(scene,'/mnt/data/navsim/maps','nuplan-maps-v1.0');cachefile=PROCESSOR._build_file_path(scenario)
 if cachefile.exists():cache=retry(lambda:pickle.load(lzma.open(cachefile,'rb')))
 else:
  cache=PROCESSOR.compute_metric_cache(scenario);cachefile.parent.mkdir(parents=True,exist_ok=True);blob=lzma.compress(pickle.dumps(cache,protocol=pickle.HIGHEST_PROTOCOL),preset=0);tmp=cachefile.with_suffix('.'+uuid.uuid4().hex+'.tmp');retry(lambda:tmp.write_bytes(blob));os.replace(tmp,cachefile)
 records=[]
 for mode,key in [('BASE','base'),('BEST_FRONT','selected')]:
  for noise,plan in enumerate(z[key]):
   score,states=pdm_score(cache,Trajectory(plan),sampling(),SIM,SCORER,TRAFFIC);endpoint=relative_to_absolute_poses(cache.ego_state.rear_axle,[StateSE2(*plan[-1])])[0];d=score.iloc[0].to_dict();assert np.isfinite(score['pdm_score']).all() and np.isfinite(states).all();d.update(token=case['token'],log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states,mode=mode,noise=noise,index=case['index'],choice=0 if mode=='BASE' else int(z['choice']),endpoint_x=endpoint.x,endpoint_y=endpoint.y,start_point_x=cache.ego_state.rear_axle.x,start_point_y=cache.ego_state.rear_axle.y);records.append(d)
 folder.mkdir(parents=True,exist_ok=True);path=folder/'RAW.pkl';tmp=path.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(records,protocol=pickle.HIGHEST_PROTOCOL));os.replace(tmp,path);d=dict(status='COMPLETE_NV2_NAVHARD_REACTIVE_SCENE',time=stamp(),token=case['token'],synthetic=case['synthetic'],records=10,raw=ref(path),prediction=ref(ROOT/'navhard/predictions'/case['token']/'COMPLETE.json'));atomic(done,d,True);return d

def worker(a):
 setup('navhard_score_pool/'+str(a.shard));check_code();cases=read(ROOT/'resources/NAVHARD_CASES.json')['cases'][a.shard::a.shards];cases=cases[:a.limit] if a.limit else cases;out=ROOT/'navhard/metric_workers'/a.scope/f'shard{a.shard:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 start=time.monotonic();rows=[]
 for attempt in range(3):
  rows=[]
  try:
   with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
    for d in pool.map(process_case,cases,chunksize=1):
     rows.append(d);atomic(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(cases),seconds=time.monotonic()-start,attempt=attempt))
   break
  except Exception as error:
   transient=isinstance(error,concurrent.futures.process.BrokenProcessPool) or any(s in str(error).lower() for s in ['disk i/o error','stale file handle','input/output error'])
   atomic(out/f'ATTEMPT{attempt}_ERROR.json',dict(time=stamp(),error=repr(error),traceback=traceback.format_exc(),resume_per_scene=True))
   if not transient or attempt==2:raise
   time.sleep(3*(attempt+1))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_NAVHARD_SCORE_SHARD',time=stamp(),scenes=len(rows),tokens=[r['token'] for r in rows],engineering_only=bool(a.limit)),True);print('NAVHARD_REACTIVE_SCORED',a.shard,len(rows),flush=True)

def merge():
 setup('navhard_merge');check_code();import numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score import create_scene_aggregators,compute_final_scores,calculate_individual_mapping_scores
 meta=read(ROOT/'resources/NAVHARD_CASES.json');mapping={(a,b):[tuple(pair) for pair in pairs] for a,b,pairs in meta['mapping']};rows=[]
 for case in meta['cases']:
  d=read(ROOT/'navhard/scores'/case['token']/'COMPLETE.json');assert sha(d['raw']['path'])==d['raw']['sha256'];rows+=retry(lambda:pickle.load(open(d['raw']['path'],'rb')))
 frame=pd.DataFrame(rows);out=ROOT/'summary/NAVHARD_TWO_STAGE';out.mkdir(parents=True,exist_ok=True);summary=[]
 for mode in ['BASE','BEST_FRONT']:
  for noise in range(5):
   df=frame[(frame['mode']==mode)&(frame['noise']==noise)].copy();assert len(df)==5912 and df['token'].nunique()==5912;final=compute_final_scores(create_scene_aggregators(mapping,df,sampling()));assert np.isfinite(final['score']).all() and np.isfinite(final['weight']).all()
   cols=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','ego_progress','time_to_collision_within_bound','lane_keeping','history_comfort','two_frame_extended_comfort','score'];total,first,second=calculate_individual_mapping_scores(final[cols+['token','weight']],mapping)
   path=out/f'{mode}_S{noise}.csv';final.sort_values('token').to_csv(path,index=False);summary.append(dict(mode=mode,noise=noise,ePDMS=float(total['score']*100),stage_one=float(first['score']*100),stage_two=float(second['score']*100),scenes=len(df),CSV=ref(path)));print('NAVHARD_SCORE',summary[-1],flush=True)
 means={mode:float(np.mean([r['ePDMS'] for r in summary if r['mode']==mode])) for mode in ['BASE','BEST_FRONT']};means['delta']=means['BEST_FRONT']-means['BASE'];atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_OFFICIAL_REACTIVE_TWO_STAGE',time=stamp(),rows=summary,mean5=means,first_stage_frames=450,second_stage_frames=5462,mapping_groups=225,official_PCL=True,official_reactive_IDM=True,original_fixed_model=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=12);p.add_argument('--workers',type=int,default=16);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);a=p.parse_args();worker(a) if a.action=='worker' else merge()
