"""Engineering-only DSW check: reuse unchanged conditioning KV across five noises."""
from pathlib import Path
import os,sys,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path[:0]=[str(B16/'frozen/train_v1'),str(B16/'frozen/feedback_v1')]
from b13_common import environment,read,atomic,stamp

def main():
 environment('S255_CROSS_NOISE_KV_DSW');import torch
 from b13_il_library import Inputs,head
 from b10_driver_teacher import sample_chain
 from b16_cross_kv import CrossKV
 torch.set_num_threads(1);assert torch.cuda.device_count()==1
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 m=read(ROOT/'resources/MODELS_V1.json')['models'][0];library=read(m['library']);physical=read(B16/'resources/PHYSICAL_INPUTS.json');cases=read(physical['cases']['path']);case=cases['cases'][cases['teacher32'][0]]
 inputs=Inputs(physical['driver_conditions']['path']);data=inputs.one(case['global_index']);model=head();cache=CrossKV(model)
 z=torch.tensor(data['z'],device='cuda')[None];mask=torch.tensor(data['mask'],device='cuda');aux=torch.tensor(data['aux'],device='cuda')[None];delta=np.load(library['artifact']['path'])['delta']
 timings=[];errors=[];hit_counts=[]
 with torch.inference_mode():
  for k in [1,2,16,32]:
   edited=z+mask[None,:,None].float()*torch.tensor(delta[k],device='cuda')[None,None]
   reference=[];states=[];hits=0;torch.cuda.synchronize();begin=time.monotonic()
   for n in range(5):
    cache.begin(True);s,t=sample_chain(model,edited,aux,case['token'],noise=n);reference.append(t.clone());states.append(s.clone());hits+=cache.hits;cache.end()
   torch.cuda.synchronize();cold=time.monotonic()-begin
   cache.begin(True);torch.cuda.synchronize();begin=time.monotonic()
   for n in range(5):
    s,t=sample_chain(model,edited,aux,case['token'],noise=n);errors.append(dict(candidate=k,noise=n,trajectory=float((t-reference[n]).abs().max()),state=float((s-states[n]).abs().max())))
   torch.cuda.synchronize();hot=time.monotonic()-begin;hit_counts.append(dict(candidate=k,cold=hits,hot=cache.hits));cache.end();timings.append(dict(candidate=k,per_call_cache_seconds=cold,cross_noise_cache_seconds=hot))
 assert max(e['trajectory'] for e in errors)<2e-4 and max(e['state'] for e in errors)<1e-6
 destination=ROOT/'engineering/CROSS_NOISE_KV_DSW_V1.json'
 atomic(destination,dict(status='PASS_DSW_SAMPLER_ONLY_CROSS_NOISE_KV_PARITY',time=stamp(),timings=timings,errors=errors,hits=hit_counts,speedup=sum(t['per_call_cache_seconds'] for t in timings)/sum(t['cross_noise_cache_seconds'] for t in timings),not_raw_image_latency=True,not_actual16_or_full_feedback_validation=True),True)
 print('DSW_CROSS_NOISE_KV_PARITY',sum(t['per_call_cache_seconds'] for t in timings)/sum(t['cross_noise_cache_seconds'] for t in timings),flush=True)
if __name__=='__main__':main()
