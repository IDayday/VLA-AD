"""Necessary raw-image cost reference, no architecture/search experiment."""
from pathlib import Path
import os,sys,json,hashlib,argparse,copy
R=Path(__file__).resolve().parents[1];X=R.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def prepare(a):
 final=read(a.selection);cfg=read(final['config']['path']);label={1.:'L1',1.5:'L15',2.:'L2'}[cfg['lambda_fixed']];native=R/f'native_actual/K32_NATIVE_{label}/formal';assert read(native/'COMPLETE.json')['status']=='COMPLETE_B16_A7_FULL_NATIVE_ACTUAL_TRAJECTORY_SCORING';out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 # A transparent unchanged native-weight link supplies the standard harness's
 # receipt layout. This is not a trained/adapted scoring checkpoint.
 root=out/'native_frozen';root.mkdir();weight=root/'weights.pt';weight.symlink_to('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth');e=root/'evaluation/TEST';e.mkdir(parents=True);original=read(native/'TEST/RESULTS.npz') if False else next(r for r in read(native/'COMPLETE.json')['rows'] if r['population']=='TEST');(e/'COMPLETE.json').write_text(json.dumps(dict(status='FROZEN_UNCHANGED_NATIVE_A7_TEST_REFERENCE',result=original['result'],source=str(native/'COMPLETE.json')))+'\n')
 panel=read(R.parent/'1102-repair_framework_consolidation_batch13/stage7_deployment/PROTOCOL.json');entry={k:final[k] for k in ['config','auxiliary','epoch']};entry.update(name='IL_NATIVE_ACTUAL_K32',Base_only=False,scorer=dict(path=str(weight.absolute()),sha256=hashlib.sha256(weight.read_bytes()).hexdigest()),unused_auxiliary_reference_not_loaded=True,native_scorer_no_training=True);panel.update(entries=[entry],selection=ref(a.selection),only_current_front=True,raw_end_to_end=True,native_actual_S0_joint_candidates=33,timing_repetitions_not_noise_seeds=True);(out/'PROTOCOL.json').write_text(json.dumps(panel,indent=2)+'\n');print('NATIVE_A7_RAW_PROTOCOL_READY',label,flush=True)
def worker(a):
 sys.path[:0]=[str(R/'frozen/train_v1'),str(X/'frozen/performance_v1'),str(R/'code'),str(X/'code')];import b13_deployment as kernel
 import native_reference_runtime as runtime;sys.modules['b13_deployment_runtime']=runtime
 out=Path(a.output);root=out/f'card{a.card:02d}';root.mkdir(parents=True,exist_ok=True);link=root/'PROTOCOL.json'
 if not link.exists():link.symlink_to(out/'PROTOCOL.json')
 kernel.BASE=root
 from types import SimpleNamespace
 kernel.benchmark(SimpleNamespace(name='IL_NATIVE_ACTUAL_K32',scope=a.scope,variants=['batch_kv_overlap','fast'],internal_score_tolerance=.002))

def identity(a):
 source=R/'engineering/native_performance_v2/card00/DSW/IL_NATIVE_ACTUAL_K32/COMPLETE.json';d=read(source);target=Path(a.output);new=read(target/'PROTOCOL.json')['entries'][0];old=read(d['entry']['config']['path']);cfg=read(new['config']['path']);assert all(old[k]==cfg[k] for k in ['K','lambda_fixed','source_protocol','native_head_source','driver_conditions']);assert d['entry']['scorer']['sha256']==new['scorer']['sha256'];assert d['status']=='PASS_B13_RAW_DEPLOYMENT_DSW';out=target/'card00/DSW/IL_NATIVE_ACTUAL_K32/COMPLETE.json';out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists();d.update(entry=new,functional_gate_source=ref(source),source_function_identity_verified=True);out.write_text(json.dumps(d,indent=2)+'\n');print('NATIVE_REFERENCE_DSW_FUNCTION_REUSED',flush=True)

def launch(a):
 import subprocess,time
 sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress
 out=Path(a.output);devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0));assert len(devices)==16 and len(cpus)>=128;logroot=out/('launch_'+a.scope);logroot.mkdir(exist_ok=False);jobs=[]
 try:
  for rank,device in enumerate(devices):
   log=(logroot/f'card{rank:02d}.log').open('x');owned=cpus[rank*8:(rank+1)*8]
   def pin(ids=owned):os.sched_setaffinity(0,ids)
   cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--output',a.output,'--scope',a.scope,'--card',str(rank)];jobs.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1'),preexec_fn=pin,stdout=log,stderr=subprocess.STDOUT),log,rank))
  total=16*(1 if a.scope=='DSW' else 640)
  while any(p.poll() is None for p,_,_ in jobs):
   failed=[(r,p.returncode) for p,_,r in jobs if p.poll() not in [None,0]]
   if failed:raise RuntimeError(failed)
   done=0
   for _,_,rank in jobs:
    root=out/f'card{rank:02d}/{a.scope}/IL_NATIVE_ACTUAL_K32'
    if (root/'COMPLETE.json').exists():done+=1 if a.scope=='DSW' else 640
    elif (root/'LIVE.json').exists():done+=read(root/'LIVE.json')['done']
   progress(done,total,'B16_native_raw_'+a.scope);time.sleep(15)
  assert all(p.returncode==0 for p,_,_ in jobs);(logroot/'COMPLETE.json').write_text(json.dumps(dict(status='PASS_NATIVE_RAW_16_INDEPENDENT_CARDS',scope=a.scope,devices=16,one_scene_per_card=True,cpu_cores_each=8))+'\n');progress(total,total,'B16_native_raw_'+a.scope)
 finally:
  for p,_,_ in jobs:
   if p.poll() is None:p.terminate()
  for p,log,_ in jobs:
   try:p.wait(timeout=30)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   log.close()

def audit(a):
 sys.path[:0]=[str(R/'frozen/train_v1'),str(X/'frozen/performance_v1')];import b13_multi_deployment as kernel
 from types import SimpleNamespace
 out=Path(a.output);kernel.folder=lambda _:out/'card00';kernel.audit(SimpleNamespace(branch='IL_v2',name='IL_NATIVE_ACTUAL_K32'))
 from b13_deployment_summary import summarize
 rows=[]
 for rank in range(16):
  p=out/f'card{rank:02d}/formal/IL_NATIVE_ACTUAL_K32/COMPLETE.json';d=read(p);assert d['scenes']==128 and d['requests']==640 and d['raw_JPEG_decode_every_request'] and not d['feature_cache_input'];rows.append(dict(card=rank,primary=rank==0,summary=summarize(read(d['timings']['path'])['rows']),hardware=d['hardware']))
 target=R/'accepted/A7_NATIVE_RAW_PERFORMANCE.json';assert not target.exists();target.write_text(json.dumps(dict(status='PASS_B16_NATIVE_A7_RAW_PERFORMANCE',rows=rows,primary_card_predeclared=0,source_images_not_feature_cache=True,selected_S0_trajectory_not_regenerated=True,only_S0_timed_not_five_evaluation_noise_seeds=True),indent=2)+'\n');print('NATIVE_A7_RAW_COST_ACCEPTED',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','identity','launch','audit']);p.add_argument('--selection',default=str(X/'resources/FINAL_MODEL_V3.json'));p.add_argument('--output',default=str(R/'deployment_native_reference_v1'));p.add_argument('--scope',default='DSW');p.add_argument('--card',type=int,default=0);a=p.parse_args();globals()[a.action](a)
