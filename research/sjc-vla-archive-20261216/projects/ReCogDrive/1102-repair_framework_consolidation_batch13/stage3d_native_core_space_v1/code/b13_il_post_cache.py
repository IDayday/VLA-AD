"""Reuse exact frozen-VLM1536 outputs, apply IL's own projector and retain mask/aux."""
from b13_common import *
import argparse
BASE=RUN/'input_cache_post/v1';S8=W/'1028-drivor_trajectory_selection_batch8/stage2'
def fetch(i,cases):
 import torch,numpy as np
 c=cases[int(i)];raw=np.array(np.load(W/'1027-route_information_diagnosis_batch7/cache/hidden_native_v1/cases'/c['token']/'final.npy',mmap_mode='r'),copy=True);p=c['cache']['path'];legacy='/mnt/sjc_workspace/ReCogDrive/'
 if p.startswith(legacy):p=str(W/p[len(legacy):])
 values=torch.load(p,map_location='cpu',weights_only=True,mmap=True);return torch.from_numpy(raw).view(torch.bfloat16).float(),values['attention_mask'].flatten().bool().numpy().copy(),values['aux'].float().flatten().numpy().copy()
def projector():
 import torch
 p=read(RUN/'behavior_teacher/COMPLETE.json')['weights'];assert sha(p['path'])==p['sha256'];state=torch.load(p['path'],map_location='cpu',weights_only=False)['state'];m=torch.nn.Linear(1536,384);m.load_state_dict({k.removeprefix('feature_encoder.'):v for k,v in state.items() if k.startswith('feature_encoder.')},strict=True);return m.cuda().eval().requires_grad_(False)
def smoke():
 environment('IL_post_cache_DSW');check_code();import torch,numpy as np
 from b13_il_model import Model
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;cases=read(S8/'manifests/CASES.json')['cases'];meta=read(NV/'resources/DATA.json');model=Model();feature=projector();comparisons=[]
 for i in sorted(meta['indices']['TRAIN'])[:3]:
  case=dict(meta['rows'][i],population='TRAIN');assert case['token']==cases[i]['token'];model.prepare(case);h,mask,aux=fetch(i,cases)
  with torch.no_grad():z=feature(h.cuda());error_h=float((h.cuda()-model.hidden[0]).abs().max());error_z=float((z-model.z[0]).abs().max());assert error_h==0. and error_z==0.,(i,error_h,error_z);assert np.array_equal(mask,model.mask.cpu().numpy());expected=torch.cat([model.features['history_trajectory'].flatten(),model.features['status_feature'],model.features['high_command_one_hot']]).numpy();assert np.array_equal(aux,expected)
  comparisons.append(dict(index=i,hidden_error=error_h,post_error=error_z,mask_equal=True,aux_equal=True))
 atomic(BASE/'DSW_GATE.json',dict(status='PASS_B13_IL_OWN_PROJECTOR_CACHE_DSW',time=stamp(),comparisons=comparisons,IL_head=ref(RUN/'behavior_teacher/COMPLETE.json'),old_RL_post384_used=False),True);print('IL_OWN_PROJECTOR_CACHE_DSW_PASS',flush=True)
def rank(a):
 environment(f'IL_post_cache/{a.scope}/{a.pool}/{a.rank}');check_code();import torch,numpy as np
 from concurrent.futures import ThreadPoolExecutor
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;cases=read(S8/'manifests/CASES.json')['cases'];ids=np.arange(64) if a.scope=='real16' else np.array_split(np.arange(115434),8)[a.pool];ids=ids[a.rank::a.world];root=BASE/a.scope/f'pool{a.pool:02d}/rank{a.rank:02d}';root.mkdir(parents=True,exist_ok=False);feature=projector();np.save(root/'indices.npy',ids);z=np.lib.format.open_memmap(root/'z.npy',mode='w+',dtype=np.float32,shape=(len(ids),2800,384));mask=np.lib.format.open_memmap(root/'mask.npy',mode='w+',dtype=bool,shape=(len(ids),2800));aux=np.lib.format.open_memmap(root/'aux.npy',mode='w+',dtype=np.float32,shape=(len(ids),24));begin=time.monotonic()
 with torch.inference_mode(),ThreadPoolExecutor(1) as loader:
  future=loader.submit(fetch,ids[0],cases) if len(ids) else None
  for j,i in enumerate(ids):
   h,m,a0=future.result()
   if j+1<len(ids):future=loader.submit(fetch,ids[j+1],cases)
   value=feature(h.cuda());assert value.shape==(2800,384) and torch.isfinite(value).all();z[j]=value.cpu().numpy();mask[j]=m;aux[j]=a0
   if j%20==0:atomic(root/'LIVE.json',dict(time=stamp(),done=j+1,total=len(ids),seconds=time.monotonic()-begin))
 z.flush();mask.flush();aux.flush();atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_IL_POST_CACHE_RANK',time=stamp(),scenes=len(ids),indices=str(root/'indices.npy'),source=ref(RUN/'behavior_teacher/COMPLETE.json'),precision='float32',mask_preserved=True,original_RL_post_reused=False),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;root=BASE/a.scope/f'pool{a.pool:02d}';root.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  log=(root/f'rank{j:02d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--scope',a.scope,'--pool',str(a.pool),'--rank',str(j),'--world','64'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,j))
 errors=[]
 for p,log,j in children:
  rc=p.wait();log.close()
  if rc:errors.append(dict(rank=j,returncode=rc))
 assert not errors,errors
 atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_IL_POST_CACHE_POOL',time=stamp(),pool=a.pool,scope=a.scope),True)
def gate():
 check_code();import numpy as np
 ids=[]
 for j in range(64):
  root=BASE/f'real16/pool00/rank{j:02d}';d=read(root/'COMPLETE.json');assert d['scenes']==1;ids+=np.load(d['indices']).tolist();z=np.load(root/'z.npy',mmap_mode='r');assert np.isfinite(z).all()
 assert sorted(ids)==list(range(64));atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_IL_POST_CACHE_REAL16',time=stamp(),scenes=64,inference_processes_per_gpu=4),True)
def merge():
 check_code();import numpy as np
 mapping=np.full((115434,2),-1,np.int64);shards=[]
 for k in range(8):
  assert read(BASE/f'formal/pool{k:02d}/COMPLETE.json')['status']=='COMPLETE_B13_IL_POST_CACHE_POOL'
  for j in range(64):
   folder=BASE/f'formal/pool{k:02d}/rank{j:02d}';d=read(folder/'COMPLETE.json');ids=np.load(d['indices']);assert (mapping[ids,0]<0).all();mapping[ids,0]=len(shards);mapping[ids,1]=np.arange(len(ids));shards.append(str(folder))
 assert (mapping>=0).all();target=BASE/'mapping.npy';assert not target.exists();np.save(target,mapping);atomic(BASE/'COMPLETE.json',dict(status='COMPLETE_B13_IL_OWN_POST384_CACHE',time=stamp(),scenes=115434,shards=shards,mapping=str(target),source=ref(RUN/'behavior_teacher/COMPLETE.json'),pre1536_cache_reused=True,RL_post384_reused=False,precision='float32',mask_preserved=True,no_baseline_scores_recomputed=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','rank','pool','gate','merge']);p.add_argument('--scope',default='formal');p.add_argument('--pool',type=int,default=0);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args();{'smoke':smoke,'rank':lambda:rank(a),'pool':lambda:pool(a),'gate':gate,'merge':merge}[a.action]()
