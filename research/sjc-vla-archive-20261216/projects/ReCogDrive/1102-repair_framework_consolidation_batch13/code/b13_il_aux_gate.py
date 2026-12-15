"""Own-IL real16 backward gate; valid cases and original G targets, no fake training set."""
from b13_common import *
import argparse,socket
def rank(a):
 environment(f'IL_aux_real16/rank{a.rank:02d}');check_code();import numpy as np,torch,torch.distributed as dist
 from torch.nn.parallel import DistributedDataParallel as DDP
 from b13_il_core import make_model
 from b13_il_library import Inputs
 from b13_il_feedback import BASE,root
 torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(20261026);torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',rank=a.rank,world_size=16);model=make_model(dict(seed=20261026,course='DIRECT3',base_family='IL_V2')).cuda();ddp=DDP(model,device_ids=[0],broadcast_buffers=False);params=[p for p in model.bridge.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=1e-5);inputs=Inputs();manifest=read(BASE/'CASES.json');ids=manifest['teacher32'][:32][a.rank::16];batch={k:[] for k in ['z','mask','aux','delta','target','probe']};probes=np.load(W/'1031-latent_selection_bottleneck_batch10/shared_assets/probe_noise/formal/draws.npy',mmap_mode='r')
 for i in ids:
  c=manifest['cases'][i];data=inputs.one(i);p=read(root(10,'real16')/'cases'/c['token']/'COMPLETE.json');out=np.load(p['arrays']['path'])
  for k in ['z','mask','aux']:batch[k].append(data[k])
  batch['delta'].append(out['delta'][1]);batch['target'].append(out['teacher_final'][1]);batch['probe'].append(np.array(probes[i]))
 e={k:torch.tensor(np.stack(v),device='cuda') for k,v in batch.items()};before=model.frozen_hash();trace=[]
 for step in range(2):
  optimizer.zero_grad(set_to_none=True);out=ddp(e);loss=16*(out['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward();grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);assert float(grad)>0 and torch.isfinite(loss);optimizer.step();trace.append(dict(step=step,loss=float(loss),gradient=float(grad)))
 assert before==model.frozen_hash();digest=hashlib.sha256()
 for k,v in sorted(model.bridge.state_dict().items()):digest.update(k.encode());digest.update(v.detach().cpu().numpy().tobytes())
 atomic(RUN/f'workflow/engineering/real16/rank{a.rank:02d}.json',dict(status='PASS_B13_IL_AUXILIARY_REAL16_RANK',time=stamp(),rank=a.rank,indices=ids,weights_sha256=digest.hexdigest(),frozen_hash=before,trace=trace),True);dist.barrier();dist.destroy_process_group()
def pool():
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
 with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
 folder=RUN/'workflow/engineering/real16';folder.mkdir(parents=True,exist_ok=True);children=[]
 for r,d in enumerate(devices):
  log=(folder/f'rank{r:02d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--rank',str(r)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=d,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,r))
 remaining=children;errors=[]
 while remaining:
  active=[]
  for p,log,r in remaining:
   rc=p.poll()
   if rc is None:active.append((p,log,r))
   else:
    log.close()
    if rc:errors.append(dict(rank=r,returncode=rc))
  if errors:
   for p,_,_ in active:p.terminate()
   for p,log,_ in active:
    try:p.wait(timeout=30)
    except subprocess.TimeoutExpired:p.kill();p.wait()
    log.close()
   raise RuntimeError(errors)
  remaining=active;time.sleep(2)
 rows=[read(folder/f'rank{r:02d}.json') for r in range(16)];assert len({r['weights_sha256'] for r in rows})==1;assert len(set(i for r in rows for i in r['indices']))==32;atomic(RUN/'workflow/REAL16_GATE.json',dict(status='PASS_B13_IL_AUXILIARY_REAL16',time=stamp(),ranks=rows,all_rank_weights_equal=True,actual_global_batch=32,original_IL_frozen=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['rank','pool']);p.add_argument('--rank',type=int,default=0);a=p.parse_args();rank(a) if a.action=='rank' else pool()
