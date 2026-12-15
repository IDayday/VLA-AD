"""Predict auxiliary behaviour only. Actual original-G candidate feedback remains independent."""
from b13_common import *
import argparse
def folder(cfg,scope):return Path(cfg.get('workflow_root',ROOT/'stage1_workflow'))/'predictions'/cfg['name']/scope
def rank(a):
 cfg=read(a.config);environment('v1_prediction/'+cfg['name']+'/'+a.scope+'/'+str(a.rank));check_code()
 import torch,numpy as np
 from b13_v1_core import Data,make_model
 from concurrent.futures import ThreadPoolExecutor
 torch.set_num_threads(1);torch.cuda.set_device(0);data=Data(cfg);root=folder(cfg,a.scope);destination=root/f'rank{a.rank:02d}/COMPLETE.json'
 if destination.exists():assert read(destination)['status']=='COMPLETE_B13_V1_PREDICTION_RANK';return
 if cfg.get('native_untrained_auxiliary_snapshot'):
  snapshot=cfg['native_untrained_auxiliary_snapshot'];parent=Path(snapshot['path']);assert ref(parent)==snapshot
 else:
  parent=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'))/'runs'/cfg['name']/a.training_scope/'epoch4/weights.pt';assert sha(parent)==read(parent.parent/'COMPLETE.json')['weights']['sha256']
 model=make_model(cfg).cuda().eval();model.set_calls(3);model.bridge.load_state_dict(torch.load(parent,map_location='cuda',weights_only=False)['bridge']);model.requires_grad_(False)
 ids=np.arange(len(data.mapping))
 if a.small:ids=np.unique(np.concatenate([np.array(data.meta['indices'][p])[:16] for p in ['TRAIN','TUNE','TEST']]))
 ids=ids[a.rank::a.world];pieces=[];begin=time.monotonic();batch=2
 def fetch(ii):return {k:v.pin_memory() for k,v in data.batch(ii).items() if k not in ['target','plans']}
 chunks=[ids[j:j+batch] for j in range(0,len(ids),batch)]
 with torch.inference_mode(),ThreadPoolExecutor(1) as loader:
  pending=loader.submit(fetch,chunks[0]) if chunks else None
  for step,ii in enumerate(chunks):
   e=pending.result()
   if step+1<len(chunks):pending=loader.submit(fetch,chunks[step+1])
   output=model({k:v.cuda(non_blocking=True) for k,v in e.items()});pieces.append(output['trajectory'].cpu().numpy())
   if step%50==0:atomic(root/f'rank{a.rank:02d}/LIVE.json',dict(time=stamp(),done=sum(len(x) for x in chunks[:step+1]),total=len(ids),seconds=time.monotonic()-begin))
 trajectories=np.concatenate(pieces) if pieces else np.zeros((0,data.candidates,8,3),np.float32);assert trajectories.shape==(len(ids),data.candidates,8,3) and np.isfinite(trajectories).all()
 result=npz(root/f'rank{a.rank:02d}/PREDICTED.npz',indices=ids,trajectories=trajectories)
 atomic(destination,dict(status='COMPLETE_B13_V1_PREDICTION_RANK',time=stamp(),rank=a.rank,world=a.world,scenes=len(ids),model=ref(parent),result=result,engineering_only=a.small,auxiliary_calls=model.calls,actual_G_not_run=True,untrained_auxiliary=bool(cfg.get('native_untrained_auxiliary_snapshot')),probe='fixed S0 probe; deployable selection sees no evaluation scores'),True)
def merge(a):
 cfg=read(a.config);check_code();import numpy as np
 root=folder(cfg,a.scope);rows=[read(root/f'rank{r:02d}/COMPLETE.json') for r in range(a.world)];assert len({r['model']['sha256'] for r in rows})==1
 packs=[np.load(r['result']['path']) for r in rows];ids=np.concatenate([r['indices'] for r in packs]);values=np.concatenate([r['trajectories'] for r in packs]);order=np.argsort(ids);ids=ids[order];values=values[order];count=len(read(cfg.get('data_manifest',str(NV/'resources/DATA.json')))['rows']);assert len(set(ids.tolist()))==len(ids) and (a.small or np.array_equal(ids,np.arange(count)))
 proof=npz(root/'PREDICTED.npz',indices=ids,trajectories=values)
 atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_V1_PREDICTIONS',time=stamp(),scenes=len(ids),model=rows[0]['model'],result=proof,engineering_only=a.small,uses_actual_nine_trajectories_as_input=False),True);print('B13_V1_PREDICTIONS_COMPLETE',cfg['name'],len(ids),flush=True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==a.world;cfg=read(a.config);root=folder(cfg,a.scope);root.mkdir(parents=True,exist_ok=True);children=[]
 for r,d in enumerate(devices):
  log=(root/f'launcher_rank{r:02d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--config',a.config,'--scope',a.scope,'--training-scope',a.training_scope,'--rank',str(r),'--world',str(a.world)]
  if a.small:cmd+=['--small']
  children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=d),stdout=log,stderr=subprocess.STDOUT),log,r))
 failed=[]
 for child,log,r in children:
  rc=child.wait();log.close()
  if rc:failed.append(dict(rank=r,returncode=rc))
 assert not failed,failed
 merge(a)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['rank','pool','merge']);p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--training-scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);p.add_argument('--small',action='store_true');a=p.parse_args();globals()[a.action](a)
