"""Frozen current single-front model on genuinely new navhard observations."""
from nv2_common import *
import argparse

def environment(label):
 setup(label)
 sys.path[:0]=[str(W/'1101-repair_selection_integration_batch11/frozen_code/r099'),str(W/'1031-latent_selection_bottleneck_batch10/frozen_code/r048'),str(S8/'frozen_code/r022'),'/mnt/yehr_workspace/DrivoR','/mnt/yehr_workspace/DrivoR/nuplan-devkit',str(W/'1016-rl_representation_analysis/code/upstream'),str(W/'1016-rl_representation_analysis/deps'),str(W/'1016-rl_representation_analysis/code')]
 import common;common.compatibility()

def runtime():
 import torch,numpy as np
 import b11_e2e_runtime as source
 from b11_backends import load
 model=read(ROOT/'resources/MODEL.json');cfg=read(model['library_config']['path']);original_apply=source.apply_fast
 def composed_apply(base,image,text,requested,caps,counts):
  original=original_apply(base,image,text,requested,caps,counts);old=original['actual_role_shifts'][:,0]
  assert torch.equal(old,original['actual_role_shifts'][:,1])
  arr=old.cpu().numpy();d=np.array(cfg['new_vectors']);cap=cfg['cap']['multiplier']*max(np.sqrt(np.mean(arr[1:]**2,axis=1)).max(),cfg['cap']['RMS_floor']);d*=np.minimum(1,cap/np.maximum(np.sqrt(np.mean(d**2,axis=1)),1e-12))[:,None];delta=torch.tensor(np.r_[2*arr[[0,*cfg['old_slots']]],d.astype('float32')],device=base.device,dtype=torch.float32);valid=(image|text)[0];interfaces=base+valid[None,:,None]*delta[:,None]
  return dict(interfaces=interfaces,actual_role_shifts=delta[:,None].expand(-1,2,-1),actual_RMS=(interfaces[:,valid].double()-base[:,valid].double()).square().mean((1,2)).sqrt())
 source.apply_fast=composed_apply
 rt=source.Runtime('NV2_FRONT',ROOT/'resources/RAW_PROTOCOL.json');native,_=load('four',model['seed']);rt.hist_encoding=native['ego'].cuda().eval().requires_grad_(False)
 return rt

def infer(rt,case,keep=False):
 import torch,numpy as np
 from b11_e2e_runtime import raw_payload,chain,noise
 out=rt.run(raw_payload(case),'batch9_kv_overlap',keep=True);state=rt.last;choice=out['choice'];selected=[np.asarray(out['trajectory'],np.float32)];base=[]
 with torch.no_grad():
  for n in range(5):
   draws=noise(case['token'],n);b,_=chain(rt.head,state['edited'][:1].cuda(),state['aux'].cuda(),draws,rt.head_cache,True);base.append(b[0].cpu().numpy())
   if n:
    p,_=chain(rt.head,state['edited'][choice:choice+1].cuda(),state['aux'].cuda(),draws,rt.head_cache,True);selected.append(p[0].cpu().numpy())
 result=dict(base=np.stack(base),selected=np.stack(selected),choice=np.array(choice),scores=state['scores'][0].numpy(),query=state['q'][0].numpy())
 if not keep:rt.last=None
 return result

def smoke():
 environment('raw_DSW_smoke');import torch,numpy as np,pickle
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.device_count()==1;rt=runtime();data=read(ROOT/'resources/DATA.json');selection=np.load(ROOT/'choices/formal/SCORES.npz');ids=data['indices']['TEST'][:2];checks=[]
 from nv2_assets import tracks
 for i in ids:
  row=data['rows'][i];raw=pickle.load(open(row['raw_path'],'rb'));f=row['frame_index'];history=raw[f-3:f+1];case=dict(index=i,token=row['token'],images=[str(Path(row['sensor_root'])/history[-1]['cams']['CAM_F0']['data_path'])],raw_states=history);actual=infer(rt,case,True);choice=int(selection['choice'][i]);assert int(actual['choice'])==choice
  popids=np.array(sorted(data['indices']['TEST']));rr=dict(row,index=i,prototype_scope='test_v1',prototype_rank=int(np.searchsorted(popids,i)%96));expected=tracks(rr,choice);errors=[float(abs(a-b).max()) for a,b in zip([actual['base'],actual['selected']],expected)];scoreerror=float(abs(actual['scores']-selection['scores'][i]).max());assert max(errors)<2e-4 and scoreerror<.001,(i,errors,scoreerror);checks.append(dict(index=i,choice=choice,trajectory_max_errors=errors,score_error=scoreerror))
 # New synthetic observation, with no cached interface or trajectory used by inference.
 case=next(r for r in read(ROOT/'resources/NAVHARD_CASES.json')['cases'] if r['synthetic']);actual=infer(rt,case);assert actual['base'].shape==actual['selected'].shape==(5,8,3) and all(np.isfinite(v).all() for v in actual.values());out=ROOT/'raw_smoke';out.mkdir(parents=True,exist_ok=True)
 with (out/'SYNTHETIC.npz').open('xb') as f:np.savez(f,**actual)
 atomic(ROOT/'resources/RAW_DSW_GATE.json',dict(status='PASS_NV2_CURRENT_MODEL_RAW_INFERENCE',time=stamp(),known_scene_replay=checks,synthetic_case=case['token'],synthetic_output=ref(out/'SYNTHETIC.npz'),single_front_only=True,choice_fixed_across_five_noises=True,Base_included=True),True);print('RAW_DSW_GATE_PASS',checks,flush=True)

def worker(a):
 environment('navhard_gpu/'+str(a.rank));check_code();import torch,numpy as np
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.device_count()==1;cases=read(ROOT/'resources/NAVHARD_CASES.json')['cases'][a.rank::a.world];cases=cases[:a.limit] if a.limit else cases;rt=runtime();out=ROOT/'navhard/inference'/a.scope/f'rank{a.rank:03d}';out.mkdir(parents=True,exist_ok=True);done=[];begin=time.monotonic()
 if (out/'COMPLETE.json').exists():return
 for case in cases:
  folder=ROOT/'navhard/predictions'/case['token'];receipt=folder/'COMPLETE.json'
  if receipt.exists():done.append(read(receipt));continue
  result=infer(rt,case);folder.mkdir(parents=True,exist_ok=True);p=folder/'TRAJECTORIES.npz';tmp=p.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez(f,**result)
  os.replace(tmp,p);d=dict(status='COMPLETE_NV2_NAVHARD_PREDICTION',time=stamp(),index=case['index'],token=case['token'],choice=int(result['choice']),artifact=ref(p),single_front=True);atomic(receipt,d,True);done.append(d);atomic(out/'LIVE.json',dict(time=stamp(),done=len(done),total=len(cases),seconds=time.monotonic()-begin))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_NAVHARD_INFERENCE_RANK',time=stamp(),rank=a.rank,world=a.world,scenes=len(done),tokens=[d['token'] for d in done],engineering_only=bool(a.limit)),True);print('NAVHARD_INFERENCE_DONE',a.rank,len(done),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=96);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);a=p.parse_args();smoke() if a.action=='smoke' else worker(a)
