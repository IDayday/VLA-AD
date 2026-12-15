from s254_common import *
import argparse,subprocess,resource

def launch(scope):
 devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
 folder=ROOT/'launches'/scope;folder.mkdir(parents=True,exist_ok=False)
 jobs=[];began=time.monotonic();cpu=time.process_time()
 try:
  for rank,device in enumerate(devices):
   log=(folder/f'rank{rank:02d}.log').open('x')
   argv=[sys.executable,'-u','-B',str(ROOT/'code/s254_infer.py'),'--scope',scope,'--rank',str(rank),'--world','16']
   child=subprocess.Popen(argv,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,S254_PHYSICAL_DEVICE=device,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
   jobs.append((child,log,rank))
  from poollib.monitor import progress
  while any(c.poll() is None for c,_,_ in jobs):
   bad=[(r,c.returncode) for c,_,r in jobs if c.poll() not in (None,0)]
   if bad:raise RuntimeError(('frozen_score_rank_failed',bad))
   progress(sum(c.poll()==0 for c,_,_ in jobs),16,'s254_frozen_'+scope);time.sleep(5)
  assert all(c.returncode==0 for c,_,_ in jobs)
  progress(16,16,'s254_frozen_'+scope)
  records=[read(ROOT/'inference'/scope/f'rank{r:02d}/COMPLETE.json') for r in range(16)]
  atomic(folder/'COMPLETE.json',dict(status='PASS_S254_ACTUAL16_INFERENCE',time=stamp(),scope=scope,devices=devices,wall_seconds=time.monotonic()-began,allocated_GPU_hours=16*(time.monotonic()-began)/3600,
       child_CPU_seconds=sum(d['CPU_seconds'] for d in records),parent_CPU_seconds=time.process_time()-cpu,
       peak_single_GPU_GiB=max(d['peak_allocated_GiB'] for d in records),training_updates=0,new_training_GPU_hours=0))
 finally:
  for c,_,_ in jobs:
   if c.poll() is None:c.terminate()
  for c,log,_ in jobs:
   try:c.wait(timeout=30)
   except subprocess.TimeoutExpired:c.kill();c.wait()
   log.close()

def accept16():
 import numpy as np
 rows=[read(ROOT/'inference/real16'/f'rank{r:02d}/COMPLETE.json') for r in range(16)]
 assert len({d['physical_device'] for d in rows})==16
 assert sum(d['outputs'][0]['scenes'] for d in rows)==2048
 assert all(d['outputs'][0]['TUNE_replay']['different_choices']==0 for d in rows)
 assert all(d['unchanged_native_E0']==dict(attention=True,heads=True) for d in rows)
 atomic(ROOT/'resources/REAL16_ACCEPTANCE.json',dict(status='PASS_S254_TRUE16_FROZEN_E0_REPLAY',time=stamp(),scenes=2048,devices=16,maximum_logit_error=max(d['outputs'][0]['TUNE_replay']['max_logit_error'] for d in rows),different_choices=0))
 print('S254_TRUE16_REPLAY_ACCEPTED',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['real16','formal','accept16']);a=p.parse_args();accept16() if a.action=='accept16' else launch(a.action)
