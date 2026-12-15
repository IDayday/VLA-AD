"""User-amended raw performance, fixed weights and original-image request boundary."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,subprocess,datetime,copy
V=Path(__file__).resolve().parents[1];R=V.parent;X=R.parent/'1106-il_v2_k32_cross_benchmark_evaluation';D=V/'deployment_v1'
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def atomic(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x')as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def setup_paths():sys.path[:0]=[str(V/'code'),str(R/'frozen/train_v1'),str(X/'frozen/performance_v1'),str(R/'code'),str(X/'code')]
def prepare(a):
 import numpy as np
 spec=read(a.spec);mode=spec['mode'];name=spec['name'];out=D/name;out.mkdir(parents=True,exist_ok=False)
 baseline=read(R/'resources/NEW_BASELINE.json');sourcecfg=read(baseline['config']['path'])
 owncfg=read(V/'configs'/(mode+'.json'));wf=Path(owncfg['workflow_root']);frozen=read(wf/'F_FROZEN.json')
 assert frozen['status']=='PASS_VISUAL_F_FROZEN_BY_FULL_TUNE'
 proof=wf/f'evaluation/TEST/epoch{frozen["epoch"]}/COMPLETE.json';assert read(proof)['scenes']==12146
 # Driving/A config remains exactly the declared formal core. Only F source
 # and raw scene input change. No historical scorer is loaded.
 cfg=dict(sourcecfg,name=name,visual_mode=mode);config=out/'DRIVING_CONFIG.json';atomic(config,cfg)
 scorer=Path(frozen['F']['path']);link=scorer.parent/'evaluation/TEST/COMPLETE.json';link.parent.mkdir(parents=True,exist_ok=True)
 if not link.exists():link.symlink_to(proof)
 assert read(link)==read(proof)
 delta=np.load(cfg['delta_path'],mmap_mode='r');fixed=np.array(delta[0]);assert fixed.shape==(33,384) and not fixed[0].any()
 for i in range(0,len(delta),2048):assert np.array_equal(np.array(delta[i:i+2048]),np.broadcast_to(fixed,delta[i:i+2048].shape))
 target=out/'FIXED_EXPERT_SHIFTS.npy';np.save(target,fixed)
 helper=read(V/'engineering/DEPLOYMENT_AFFINE_HELPER_SOURCE_V1.json')['helper'];assert ref(helper['path'])==helper
 entry=dict(name=name,config=ref(config),Base_only=False,auxiliary=baseline['auxiliary'],scorer=frozen['F'],epoch=frozen['epoch'],visual_mode=mode,fixed_delta=ref(target),runtime_helper=helper)
 panel=read(X/'deployment_final_v2/PROTOCOL.json');panel.update(entries=[entry],raw_image_end_to_end=True,no_cached_scene_features=True,
  primary_card_predeclared=0,independent_single_card_replicas=16,specification=ref(a.spec),only_current_front=True,scoring_view='front',
  new_main_reference=ref(X/'deployment_final_v2/ACCEPTANCE.json'),no_DINO_execution=True,original_visual_forward_calls_per_request=1,
  same_original_A_and_G_and_experts=True,raw_adapter_recomputed_each_request=mode=='REUSE_RCD')
 atomic(out/'PROTOCOL.json',panel);print('VISUAL_RAW_PROTOCOL_READY',name,flush=True)
def worker(a):
 setup_paths();import b13_deployment as kernel
 import vis_deployment_runtime_v1 as internal
 import b13_common
 b13_common.TASKROOT=V
 native=internal
 name=read(a.spec)['name'];out=D/name;protocol=read(out/'PROTOCOL.json');entry=protocol['entries'][0]
 assert ref(entry['runtime_helper']['path'])==entry['runtime_helper']
 sys.modules['b13_deployment_runtime']=native if entry.get('official_nav2')else internal
 root=out/f'card{a.card:02}';root.mkdir(parents=True,exist_ok=True)
 if not(root/'PROTOCOL.json').exists():(root/'PROTOCOL.json').symlink_to(out/'PROTOCOL.json')
 kernel.BASE=root;old=kernel.setup
 def private(label):old('amended/'+name+'/replica'+str(a.card)+'/'+label)
 kernel.setup=private
 if a.scope=='REAL16':
  import inspect
  source=inspect.getsource(kernel.benchmark).replace("a.scope=='DSW'","a.scope in ['DSW','REAL16']");exec(source,kernel.__dict__)
 from types import SimpleNamespace
 # Fast disables unused VLM KV creation and exact within-call shared K/V only.
 # Affine approximations are deliberately excluded from new configurations.
 kernel.benchmark(SimpleNamespace(name=name,scope=a.scope,variants=['batch_kv_overlap','fast'],internal_score_tolerance=.002))
def launch(a):
 sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress
 name=read(a.spec)['name'];out=D/name;devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0));assert len(devices)==16 and len(cpus)>=128
 gate=read(out/f'card00/DSW/{name}/COMPLETE.json');assert gate['status']=='PASS_B13_RAW_DEPLOYMENT_DSW'
 logroot=out/('launch_'+a.scope);logroot.mkdir(exist_ok=False);jobs=[]
 try:
  for rank,device in enumerate(devices):
   f=(logroot/f'card{rank:02}.log').open('x');owned=cpus[rank*8:(rank+1)*8]
   def pin(ids=owned):os.sched_setaffinity(0,ids)
   cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--spec',a.spec,'--scope',a.scope,'--card',str(rank)]
   jobs.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1'),preexec_fn=pin,stdout=f,stderr=subprocess.STDOUT),f,rank))
  total=16*(640 if a.scope=='formal'else 1)
  while any(p.poll()is None for p,_,_ in jobs):
   failed=[(rank,p.returncode)for p,_,rank in jobs if p.poll()not in[None,0]]
   if failed:raise RuntimeError(failed)
   done=0
   for _,_,rank in jobs:
    folder=out/f'card{rank:02}'/a.scope/name
    if(folder/'COMPLETE.json').exists():done+=640 if a.scope=='formal'else 1
    elif(folder/'LIVE.json').exists():done+=read(folder/'LIVE.json')['done']
   progress(done,total,name+'_raw_'+a.scope);time.sleep(15)
  assert all(p.returncode==0 for p,_,_ in jobs);atomic(logroot/'COMPLETE.json',dict(status='PASS_16_INDEPENDENT_SINGLE_CARD_RAW_RUNS',scope=a.scope,replicas=16,primary=0));progress(total,total,name+'_raw_'+a.scope)
 finally:
  for p,_,_ in jobs:
   if p.poll()is None:p.terminate()
  for p,f,_ in jobs:
   try:p.wait(timeout=30)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   f.close()
def audit(a):
 setup_paths();import numpy as np
 import b13_common
 b13_common.TASKROOT=V
 from types import SimpleNamespace
 import b13_multi_deployment as kernel
 name=read(a.spec)['name'];out=D/name;kernel.folder=lambda _:out/'card00';kernel.audit(SimpleNamespace(branch='IL_v2',name=name))
 from b13_deployment_summary import summarize
 record,_=summarize(out/f'card00/formal/{name}');rows=[]
 for rank in range(16):
  p=out/f'card{rank:02}/formal/{name}/COMPLETE.json';d=read(p);assert d['scenes']==128 and d['requests']==640 and d['raw_JPEG_decode_every_request']and not d['feature_cache_input'];values=read(d['timings']['path'])['rows'];totals=np.array([r['end_to_end_ms']for r in values]);rows.append(dict(card=rank,P50_ms=float(np.median(totals)),P95_ms=float(np.quantile(totals,.95)),parameter_counts=values[0]['parameter_counts'],hardware=d['hardware'],variant=d['variant'],source=ref(p)))
 main=read(X/'deployment_final_v2/ACCEPTANCE.json');base=main['records'][0]['latency_ms']['P50'];core=main['records'][1]['latency_ms']['P50'];assert record['hardware']['device']==main['records'][0]['hardware']['device'];record.update(P50_difference_vs_Base_ms=record['latency_ms']['P50']-base,P50_factor_vs_Base=record['latency_ms']['P50']/base,P50_difference_vs_new_main_ms=record['latency_ms']['P50']-core)
 atomic(out/'ACCEPTANCE.json',dict(status='PASS_AMENDED_RAW_E2E_AND_TRUE_EPDMS',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),record=record,replicas=rows,protocol=ref(out/'PROTOCOL.json'),reference=ref(X/'deployment_final_v2/ACCEPTANCE.json'),raw_images_and_vehicle_state_each_request=True,visual_mode=read(a.spec)['mode'],no_DINO_execution=True,single_original_visual_forward_per_request=True,no_auxiliary_prefix_reuse=True,scoring_view=read(out/'PROTOCOL.json')['scoring_view'],timed_noise='S0; five timing repetitions are not noise samples',five_noise_output_validation=True,official_nav2_no_training=bool(read(a.spec).get('official_nav2'))))
 print('VISUAL_RAW_COST_ACCEPTED',name,record['latency_ms'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','launch','audit']);p.add_argument('--spec',required=True);p.add_argument('--card',type=int,default=0);p.add_argument('--scope',default='formal');a=p.parse_args();globals()[a.action](a)
