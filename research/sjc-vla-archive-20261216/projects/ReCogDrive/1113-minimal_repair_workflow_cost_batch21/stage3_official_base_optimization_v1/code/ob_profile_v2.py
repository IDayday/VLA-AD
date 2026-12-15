"""Actual pure-official graph FLOPs, separately from all latency measurements."""
from ob_common_v1 import *
import argparse,subprocess,socket


def collect(model,raw,breakdown=False):
 import torch
 from b21_flop_counter_v4 import CounterMode
 rows={};restores=[]
 def wrap(obj,key,label):
  original=getattr(obj,key)
  def forward(*args,**kwargs):
   with CounterMode() as c:out=original(*args,**kwargs)
   rows.setdefault(label,[]).append(c.result());return out
  setattr(obj,key,forward);restores.append((obj,key,original))
 if breakdown:
  wrap(model.agent.backbone.model,'forward','official_VLM_including_vocab_logits')
  wrap(model.agent.action_head,'get_action','official_G5_including_interface')
 try:
  with torch._dynamo.config.patch(disable=True):
   if breakdown:result=model.run(raw)
   else:
    with CounterMode() as c:result=model.run(raw)
    rows['whole_official_request']=[c.result()]
 finally:
  for obj,key,original in restores:setattr(obj,key,original)
 return result,rows


def worker(a):
 import torch,numpy as np
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 setup('profile')
 from ob_native_runtime_v1 import Runtime
 from ob_measure_v1 import payload
 from ic_profile_v4 import summarize
 model=Runtime();p=read(S2/'manifests/PROTOCOL.json');cases={c['index']:c for c in p['cases']}
 ids=p['main_indices'][a.rank::a.world] if a.scope=='formal' else [p['main_indices'][0]]
 folder=ROOT/'official_profiles_v2'/a.scope/f'rank{a.rank:02}';folder.mkdir(parents=True,exist_ok=False);rows=[]
 for i in ids:
  raw=payload(cases[i]);reference=model.run(raw);actual,counts=collect(model,raw);second,stages=collect(model,raw,True)
  error=max(float(abs(np.asarray(v['trajectory'])-np.asarray(reference['trajectory'])).max()) for v in [actual,second]);assert error<2e-4
  total=summarize(counts);parts={k:summarize({k:v}) for k,v in stages.items()};assert not total['formula_errors']
  row=dict(index=i,total=total,stages=parts,reference_trajectory=reference['trajectory'],profiled_trajectory=actual['trajectory'],stage_profiled_trajectory=second['trajectory'],maximum_trajectory_error=error,
   matrix_residual=total['registered_matrix_FLOPs']-sum(v['registered_matrix_FLOPs'] for v in parts.values()),scalar_residual=total['scalar_estimated_FLOPs']-sum(v['scalar_estimated_FLOPs'] for v in parts.values()))
  assert row['matrix_residual']==0 and row['scalar_residual']>=0
  save(folder/f'case{i:06d}.json',dict(row,full_counts=counts,full_stage_counts=stages));rows.append(row)
  save(folder/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(ids)),replace=True)
 save(folder/'COMPLETE.json',dict(status='COLLECTED_S3_OFFICIAL_ACTUAL_FLOPS_AWAIT_COVERAGE_REVIEW',time=stamp(),rank=a.rank,world=a.world,scope=a.scope,rows=rows,official_runtime=model.metadata,
  compiler_disabled_only_for_separate_counting=True,actual_uninstrumented_compiled_output_verified=True,no_latency_claim=True))
 model.close();print('B21_S3_OFFICIAL_PROFILE_DONE',a.scope,a.rank,flush=True)


def launch(a):
 devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0));assert len(devices)==16 and len(cpus)>=128
 root=ROOT/'official_profiles_v2/formal/launcher';root.mkdir(parents=True,exist_ok=False);jobs=[]
 try:
  for rank,device in enumerate(devices):
   log=(root/f'rank{rank:02}.log').open('x');own=cpus[rank*8:(rank+1)*8]
   def pin(allowed=own):os.sched_setaffinity(0,allowed)
   jobs.append((subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope','formal','--rank',str(rank),'--world','16'],stdout=log,stderr=subprocess.STDOUT,preexec_fn=pin,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,LOCAL_RANK='0',PYTHONDONTWRITEBYTECODE='1')),log,rank))
  for child,log,rank in jobs:assert child.wait()==0,rank;log.close();progress(rank+1,16,'S3_official_profile')
  rows=[]
  for _,_,rank in jobs:rows+=read(root.parent/f'rank{rank:02}/COMPLETE.json')['rows']
  assert sorted(v['index'] for v in rows)==sorted(read(S2/'manifests/PROTOCOL.json')['main_indices'])
  save(root.parent/'COMPLETE.json',dict(status='COLLECTED_S3_OFFICIAL_128_ACTUAL_FLOPS_AWAIT_AUDIT',time=stamp(),rows=rows))
 finally:
  for c,_,_ in jobs:
   if c.poll() is None:c.terminate()
  for c,log,_ in jobs:c.wait();log.close()


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch']);p.add_argument('--scope',choices=['DSW','formal'],default='DSW');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args()
 if a.scope=='DSW':
  import fcntl
  lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
 globals()[a.action](a)
