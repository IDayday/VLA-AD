"""Ordinary non-CEM single-front inference; cache observed interfaces for later Oracle."""
from nv2_common import *
from nv2_main_assets import MAIN,RUN
import argparse,pickle
def runtime():
 from nv2_raw_inference import environment
 environment('noncem_raw');import torch
 import b11_e2e_runtime as source
 from b11_backends import load
 original=source.apply_fast
 def double(z,image,text,requested,caps,counts):
  out=original(z,image,text,requested,caps,counts);shift=out['actual_role_shifts'];assert torch.equal(shift[:,0],shift[:,1]);rt.original_delta=shift[:,0].detach();shift=2*shift;return dict(interfaces=z+image[0][None,:,None]*shift[:,0,None]+text[0][None,:,None]*shift[:,1,None],actual_role_shifts=shift,actual_RMS=2*out['actual_RMS'])
 source.apply_fast=double;rt=source.Runtime('MAIN_DOUBLE',MAIN/'resources/RAW_PROTOCOL.json');rt.hist_encoding=load('four',20261027)[0]['ego'].cuda().eval().requires_grad_(False);return rt

def infer(rt,case):
 import torch,numpy as np
 from b11_e2e_runtime import raw_payload,chain,noise
 result=rt.run(raw_payload(case),'batch9_kv_overlap',keep=True);state=rt.last;choice=result['choice'];selected=[np.asarray(result['trajectory'],np.float32)]
 with torch.no_grad():
  for n in range(1,5):
   plan,_=chain(rt.head,state['edited'][choice:choice+1].cuda(),state['aux'].cuda(),noise(case['token'],n),rt.head_cache,True);selected.append(plan[0].cpu().numpy())
 delta=rt.original_delta.cpu().numpy();catalogue=np.concatenate([delta,2*delta[1:]]);assert catalogue.shape==(17,384);interface=dict(z=state['z'].numpy(),mask=state['mask'].bool().numpy(),aux=state['aux'].numpy(),delta=catalogue);out=dict(selected=np.stack(selected),choice=np.array(choice),scores=state['scores'][0].numpy(),query=state['q'][0].numpy());rt.last=None;return out,interface

def save(case,plans,interface):
 import numpy as np
 folder=MAIN/'navhard/predictions'/case['token'];folder.mkdir(parents=True,exist_ok=True);path=folder/'TRAJECTORIES.npz';tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,**plans)
 os.replace(tmp,path);ip=MAIN/'navhard/interfaces'/(case['token']+'.npz');ip.parent.mkdir(parents=True,exist_ok=True)
 with ip.open('xb') as f:np.savez(f,**interface)
 d=dict(status='COMPLETE_NV2_NON_CEM_RAW_SCENE',time=stamp(),index=case['index'],token=case['token'],choice=int(plans['choice']),artifact=ref(path),interface=ref(ip),no_CEM=True,training_memory_absent=True);atomic(folder/'COMPLETE.json',d,True);return d

def smoke():
 from nv2_raw_inference import environment
 environment('noncem_raw_DSW');import torch,numpy as np
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;rt=runtime();meta=read(ROOT/'resources/DATA.json');checks=[];expected=np.load(RUN/'epoch2/evaluation/TEST/RESULTS.npz');loc={int(i):j for j,i in enumerate(expected['indices'])};old=np.load(B8/'cache/candidates/D_C8_double/TRAJECTORIES.npy',mmap_mode='r')
 for i in sorted(meta['indices']['TEST'])[:2]:
  row=meta['rows'][i];raw=pickle.load(open(row['raw_path'],'rb'));f=row['frame_index'];case=dict(index=i,token=row['token'],raw_states=raw[f-3:f+1],images=[str(Path(row['sensor_root'])/raw[f]['cams']['CAM_F0']['data_path'])]);out,interface=infer(rt,case);error=float(abs(out['scores']-expected['scores'][loc[i]]).max());assert error<.001 and int(out['choice'])==int(expected['choice'][loc[i]]);trajectory_error=float(abs(out['selected']-old[i,int(out['choice'])]).max());assert trajectory_error<2e-4;checks.append(dict(index=i,score_error=error,choice_exact=True,trajectory_max_error=trajectory_error))
 case=next(r for r in read(ROOT/'resources/NAVHARD_CASES.json')['cases'] if r['synthetic']);out,interface=infer(rt,case);assert np.isfinite(out['selected']).all();save(case,out,interface);atomic(MAIN/'resources/DSW_RAW_GATE.json',dict(status='PASS_NV2_NON_CEM_RAW_DSW',time=stamp(),checks=checks,new_synthetic=case['token'],training_memory_absent=True),True);print('NON_CEM_RAW_DSW_PASS',checks,flush=True)

def worker(a):
 from nv2_raw_inference import environment
 environment('noncem_raw/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.device_count()==1;cases=read(ROOT/'resources/NAVHARD_CASES.json')['cases'][a.rank::a.world];cases=cases[:a.limit] if a.limit else cases;out=MAIN/'raw_workers'/a.scope/f'rank{a.rank:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 rt=runtime();rows=[];start=time.monotonic()
 for case in cases:
  receipt=MAIN/'navhard/predictions'/case['token']/'COMPLETE.json'
  if receipt.exists():rows.append(read(receipt));continue
  plans,interface=infer(rt,case);assert np.isfinite(plans['selected']).all();rows.append(save(case,plans,interface));atomic(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(cases),seconds=time.monotonic()-start))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_NON_CEM_RAW_RANK',time=stamp(),scenes=len(rows),tokens=[r['token'] for r in rows],engineering_only=bool(a.limit)),True);print('NON_CEM_RAW_RANK_DONE',a.rank,len(rows),flush=True)

def gate():
 setup('noncem_real16_gate');check_code();import numpy as np
 rows=[]
 for rank in range(16):
  d=read(MAIN/f'raw_workers/real16/rank{rank:03d}/COMPLETE.json');assert d['engineering_only'] and d['scenes']==1
  for token in d['tokens']:
   r=read(MAIN/'navhard/predictions'/token/'COMPLETE.json');assert sha(r['artifact']['path'])==r['artifact']['sha256'];z=np.load(r['artifact']['path']);assert z['selected'].shape==(5,8,3) and z['scores'].shape==(9,) and np.isfinite(z['selected']).all() and int(z['choice'])==z['scores'].argmax();assert sha(r['interface']['path'])==r['interface']['sha256'];rows.append(dict(token=token,choice=int(z['choice']),finite=True))
 assert read(MAIN/'resources/DSW_RAW_GATE.json')['status']=='PASS_NV2_NON_CEM_RAW_DSW';atomic(MAIN/'resources/REAL_GPU_GATE.json',dict(status='PASS_NV2_NON_CEM_RAW_REAL16',time=stamp(),rows=rows,no_CEM=True),True);print('NON_CEM_REAL16_GATE_PASS',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker','gate']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=96);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);a=p.parse_args();{'smoke':smoke,'worker':lambda:worker(a),'gate':gate}[a.action]()
