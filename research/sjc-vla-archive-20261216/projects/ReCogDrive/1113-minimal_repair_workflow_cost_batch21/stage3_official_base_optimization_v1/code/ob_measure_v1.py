"""Pure official single-card replicas; raw bytes every call, no profiler here."""
from ob_common_v1 import *
import argparse,subprocess,socket


def payload(case):
 begin=time.perf_counter();return dict(case=case,jpeg=[Path(case['images'][0]).read_bytes()],storage_read_ms=1000*(time.perf_counter()-begin))


def worker(a):
 import torch,numpy as np
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.device_count()==1
 from ob_native_runtime_v1 import Runtime
 torch.cuda.reset_peak_memory_stats();model=Runtime();load_peak=torch.cuda.max_memory_allocated()
 p=read(S2/'manifests/PROTOCOL.json');cases={c['index']:c for c in p['cases']};gold=np.load(p['reference_sources']['IL_BASE']['reference']['path']);where={int(i):j for j,i in enumerate(gold['indices'])}
 ids=p['main_indices'] if a.scope=='formal' else [p['main_indices'][j] for j in [0,1,32,127]]
 root=ROOT/'official_timing'/a.scope/f'card{a.rank:02}';root.mkdir(parents=True,exist_ok=False)
 choices=[];trajectories=[];checks=[]
 for i in ids:
  values=[model.run(payload(cases[i]),noise=n)['trajectory'] for n in range(5)]
  error=float(abs(np.asarray(values)-gold['trajectories'][where[i]]).max());assert error<2e-4,(i,error)
  trajectories.append(values);choices.append([0]*5);checks.append(dict(index=i,maximum_trajectory_error=error))
  save(root/'VALIDATION_LIVE.json',dict(time=stamp(),done=len(checks),total=len(ids)),replace=True)
 path=root/'VALIDATION.npz'
 with path.open('xb') as f:np.savez(f,indices=ids,trajectories=np.asarray(trajectories),choices=np.asarray(choices),reference=gold['trajectories'][[where[i] for i in ids]])
 if a.scope=='formal':
  torch.cuda.empty_cache();warm=[model.run(payload(cases[p['warm_indices'][j%16]]))['end_to_end_ms'] for j in range(32)];rows=[]
  from concurrent.futures import ThreadPoolExecutor
  def load(case):
   begin=time.perf_counter();raw=payload(case);raw['read_begin']=begin;raw['read_end']=time.perf_counter();return raw
  with ThreadPoolExecutor(1) as reader:
   for repetition in range(5):
    order=np.random.default_rng(2026111380+repetition).permutation(ids).tolist();future=reader.submit(load,cases[order[0]])
    for j,i in enumerate(order):
     begin=time.perf_counter();raw=future.result();wait=1000*(time.perf_counter()-begin)
     if j+1<len(order):future=reader.submit(load,cases[order[j+1]])
     value=model.run(raw);end=time.perf_counter();assert float(abs(np.asarray(value['trajectory'])-gold['trajectories'][where[i],0]).max())<2e-4
     value.update(repetition=repetition,input_wait_ms=wait,file_read_to_host_output_ms=1000*(end-raw['read_begin']),
      consumer_wait_to_host_output_ms=1000*(end-begin),prefetch_lead_ms=1000*max(0.,begin-raw['read_end']))
     rows.append(value)
     if len(rows)%16==0:save(root/'LIVE.json',dict(time=stamp(),done=len(rows),total=640),replace=True)
  save(root/'TIMINGS.json',dict(rows=rows))
 else:warm=[]
 save(root/'COMPLETE.json',dict(status='PASS_S3_OFFICIAL_REAL16_FUNCTIONAL_GATE' if a.scope=='REAL16' else 'COMPLETE_S3_OFFICIAL_RAW_TIMING_AWAIT_AUDIT',time=stamp(),
  rank=a.rank,scope=a.scope,scenes=len(ids),requests=640 if a.scope=='formal' else 20,warmup_requests=len(warm),warmup_ms=warm,
  validation=ref(path),timings=ref(root/'TIMINGS.json') if a.scope=='formal' else None,checks=checks,official_runtime=model.metadata,
  initial_model_peak_allocated_bytes=load_peak,hardware=dict(device=torch.cuda.get_device_name(0),pod=socket.gethostname(),torch=torch.__version__,CPU_affinity=sorted(os.sched_getaffinity(0)),physical_device=os.getenv('OB_DEVICE')),
  no_profile_inside_timing=True,raw_JPEG_decode_every_request=True,no_custom_model_optimization=True))
 model.close();print('B21_S3_OFFICIAL_RAW_CARD_DONE',a.scope,a.rank,flush=True)


def launch(a):
 assert read(ROOT/'acceptance/DSW_NATIVE_V1.json')['status'].startswith('PASS')
 if a.scope=='formal':assert read(ROOT/'official_timing/REAL16/COMPLETE.json')['status']=='PASS_S3_PURE_OFFICIAL_ALL_16_GPU_GATE'
 devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0));assert len(devices)==16 and len(cpus)>=128
 root=ROOT/'official_timing'/a.scope/'launcher';root.mkdir(parents=True,exist_ok=False);jobs=[]
 try:
  for rank,device in enumerate(devices):
   log=(root/f'card{rank:02}.log').open('x');own=cpus[rank*8:(rank+1)*8]
   def pin(allowed=own):os.sched_setaffinity(0,allowed)
   jobs.append((subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank)],
    stdout=log,stderr=subprocess.STDOUT,preexec_fn=pin,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,LOCAL_RANK='0',OB_DEVICE=device,PYTHONDONTWRITEBYTECODE='1')),log,rank))
  while any(c.poll() is None for c,_,_ in jobs):
   bad=[(rank,c.returncode) for c,_,rank in jobs if c.poll() not in [None,0]];assert not bad,bad
   done=0
   for _,_,rank in jobs:
    folder=root.parent/f'card{rank:02}'
    if (folder/'COMPLETE.json').exists():done+=640 if a.scope=='formal' else 4
    elif (folder/'LIVE.json').exists():done+=read(folder/'LIVE.json')['done']
   progress(done,16*(640 if a.scope=='formal' else 4),'S3_official_'+a.scope);time.sleep(15)
  assert all(c.returncode==0 for c,_,_ in jobs)
  save(root.parent/'COMPLETE.json',dict(status='PASS_S3_PURE_OFFICIAL_ALL_16_GPU_GATE' if a.scope=='REAL16' else 'COMPLETE_S3_OFFICIAL_ALL_RAW_REPLICAS_AWAIT_AUDIT',time=stamp(),replicas=16,primary_card=0,sources=[ref(root.parent/f'card{rank:02}/COMPLETE.json') for _,_,rank in jobs]))
 finally:
  for c,_,_ in jobs:
   if c.poll() is None:c.terminate()
  for c,log,_ in jobs:c.wait();log.close()


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch']);p.add_argument('--scope',choices=['REAL16','formal'],required=True);p.add_argument('--rank',type=int,default=0);a=p.parse_args();globals()[a.action](a)
