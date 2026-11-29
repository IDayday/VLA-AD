"""Interrupt our own three-step run, resume it, and compare to the uninterrupted run."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import torch

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/root/miniconda3/envs/navsim/bin/python'

def main():
 p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 args.output.mkdir(exist_ok=False,parents=True);start=time.monotonic()
 cfg=json.loads((args.reference/'training_config.json').read_text())
 assert cfg['steps']==3 and cfg['source']=='recovery' and cfg['arm']=='GS'
 common=[PYTHON,str(ROOT/'tools/train_recovery.py')]
 for key in ['labels_summary','source','arm','steps','batch_size','seed','lr','weight_decay','warmup_steps']:
  common += ['--'+key.replace('_','-'),str(cfg[key])]
 assert cfg['pair_list'] is None
 interrupted=args.output/'interrupted';resumed=args.output/'resumed'
 with (args.output/'interrupted.log').open('x') as log:
  child=subprocess.Popen(common+['--output',str(interrupted)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  (args.output/'interrupted.pid').write_text(str(child.pid))
  signalled=False
  while child.poll() is None:
   step_file=interrupted/'steps.jsonl'
   if step_file.exists() and step_file.stat().st_size and not signalled:
    lines=step_file.read_text().splitlines()
    if lines:
     first=json.loads(lines[0]);assert first['step']==1
     child.send_signal(signal.SIGTERM);signalled=True
     (args.output/'signal.json').write_text(json.dumps({'pid':child.pid,'signal':'SIGTERM','observed_step':1,'elapsed_seconds':time.monotonic()-start}))
   if time.monotonic()-start>180:
    child.send_signal(signal.SIGTERM)
    try:child.wait(timeout=15)
    except subprocess.TimeoutExpired:child.kill();child.wait()
    raise TimeoutError('Interrupted-run budget exceeded')
   time.sleep(.002)
  assert child.returncode==0 and signalled
 before=json.loads((interrupted/'summary.json').read_text())
 assert before['status']=='stopped_at_boundary' and 0<before['optimizer_updates']<3,before
 with (args.output/'resumed.log').open('x') as log:
  result=subprocess.run(common+['--output',str(resumed),'--resume',str(interrupted/'checkpoint.pt')],
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=180)
 assert result.returncode==0
 final=json.loads((resumed/'summary.json').read_text());assert final['status']=='passed' and final['optimizer_updates']==3
 a=torch.load(args.reference/'checkpoint.pt',map_location='cpu',weights_only=False)
 b=torch.load(resumed/'checkpoint.pt',map_location='cpu',weights_only=False)
 differences=[];maximum=0.;tensor_count=0
 def compare(x,y,path):
  nonlocal maximum,tensor_count
  if isinstance(x,torch.Tensor):
   tensor_count+=1;assert x.shape==y.shape and x.dtype==y.dtype,path
   if not torch.equal(x,y):
    error=float((x.double()-y.double()).abs().max());maximum=max(maximum,error)
    differences.append({'path':path,'max_abs_error':error})
  elif isinstance(x,dict):
   assert set(x)==set(y),path
   for k in x:compare(x[k],y[k],path+'/'+str(k))
  elif isinstance(x,(list,tuple)):
   assert len(x)==len(y),path
   for i,(u,v) in enumerate(zip(x,y)):compare(u,v,path+'/'+str(i))
  else:assert x==y,path
 for key in ['state_dict','optimizer','sampler_state','torch_rng','cuda_rng','pair_ids','completed_steps']:
  compare(a[key],b[key],key)
 report={'status':'passed' if not differences else 'failed_exact_reproducibility',
         'interrupted_after_updates':before['optimizer_updates'],'resumed_to_updates':final['optimizer_updates'],
         'compared_tensors':tensor_count,'max_abs_error':maximum,'differences':differences,
         'reference':str(args.reference),'resumed':str(resumed),'wall_seconds':time.monotonic()-start}
 (args.output/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
 assert not differences,'Resume differs from uninterrupted reference; inspect before full training'

if __name__=='__main__':main()
