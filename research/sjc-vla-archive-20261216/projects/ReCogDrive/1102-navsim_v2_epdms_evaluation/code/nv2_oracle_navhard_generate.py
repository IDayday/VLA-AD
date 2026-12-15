"""Offline original/double bank outputs; no CEM, no learned trajectory selector."""
from nv2_common import *
import argparse,io
from nv2_oracle_common import ORACLE

class Generator:
 def __init__(self):
  import torch
  from transformers import AutoModel
  from b10_driver_teacher import load_head
  from b10_synthetic_assets import numeric
  from b11_e2e_runtime import CrossKV
  original=AutoModel.from_pretrained
  def eager(*args,**kwargs):kwargs['use_flash_attn']=False;return original(*args,**kwargs)
  AutoModel.from_pretrained=eager
  from model.recogdrive_backbone import RecogDriveBackbone
  self.backbone=RecogDriveBackbone('internvl',read(W/'1016-rl_representation_analysis/configs/repair_final_baseline.json')['vlm'],'cuda').eval().requires_grad_(False);self.backbone.model.language_model.lm_head.forward=lambda x:x
  self.head=load_head().requires_grad_(False);self.cache=CrossKV(self.head);self.factory,self.physics,self.program=numeric();self.factory.program_guard(self.program)
 def inputs(self,case):
  import torch,numpy as np
  from PIL import Image
  from model.utils.internvl_preprocess import load_image
  from b11_e2e_runtime import raw_payload,observations,prepare_vlm,apply_fast
  payload=raw_payload(case);front=Image.open(io.BytesIO(payload['jpeg'][0])).convert('RGB');features,aux,ego=observations(case);pixels=load_image(np.asarray(front),max_num=12);host,flags=prepare_vlm(self.backbone,features,pixels);inputs={k:v.cuda(non_blocking=True) for k,v in host.items()};aux_cpu=aux.numpy()[0];aux=aux.cuda()
  with torch.no_grad():
   result=self.backbone.model(**inputs,image_flags=flags,use_cache=True,output_hidden_states=False,return_dict=True);z=self.head.feature_encoder(result.logits.float());image=(inputs['input_ids']==self.backbone.img_context_token_id)&inputs['attention_mask'].bool();text=inputs['attention_mask'].bool()&~image;counts=[int(image.sum()),int(text.sum())];roles=torch.stack([z[0,image[0]].double().mean(0),z[0,text[0]].double().mean(0)]).cpu().numpy();req=self.factory.predict_case(self.program,roles,np.array(counts,np.int64),aux_cpu);requested=torch.tensor(np.r_[np.zeros((1,2,384),np.float32),req['requested_shifts_float32']],device='cuda');caps=torch.tensor(np.r_[0.,req['cap_RMS_float64']],device='cuda',dtype=torch.float64);edited=apply_fast(z,image,text,requested,caps,counts);delta=edited['actual_role_shifts'][:,0];assert torch.equal(delta,edited['actual_role_shifts'][:,1]);catalogue=torch.cat([delta,2*delta[1:]],0);mask=image|text
  return z.detach(),mask.detach(),aux.detach(),catalogue.detach()
 def generate(self,case,inputs=None,selected=None):
  import torch,numpy as np
  from b11_e2e_runtime import chain,noise
  z,mask,aux,delta=self.inputs(case) if inputs is None else inputs;indices=list(range(17)) if selected is None else selected;plans=[]
  with torch.no_grad():
   for k in indices:
    branch=z+mask.float()[...,None]*delta[k:k+1,None];vv=[]
    for n in range(5):p,_=chain(self.head,branch,aux,noise(case['token'],n),self.cache,True);vv.append(p[0].cpu().numpy())
    plans.append(vv)
  return np.array(plans),(z,mask,aux,delta)

class CachedGenerator(Generator):
 """The non-CEM main evaluation already saved these exact ordinary VLM outputs."""
 def __init__(self):
  from b10_driver_teacher import load_head
  from b11_e2e_runtime import CrossKV
  self.head=load_head().requires_grad_(False);self.cache=CrossKV(self.head)
 def inputs(self,case):
  import torch,numpy as np
  path=ROOT/'main_no_cem/navhard/interfaces'/(case['token']+'.npz')
  with np.load(path) as z:
   result=tuple(torch.tensor(z[k],device='cuda') for k in ['z','mask','aux','delta'])
  assert result[-1].shape==(17,384);return result

def cached_smoke():
 from nv2_raw_inference import environment
 environment('oracle_two_cached_generator_DSW');import torch,numpy as np
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;token=read(ORACLE/'resources/DSW_GENERATOR_GATE.json')['new_synthetic'];case=next(c for c in read(ROOT/'resources/NAVHARD_CASES.json')['cases'] if c['token']==token);actual,_=CachedGenerator().generate(case);expected=np.load(ORACLE/'navhard_candidates'/token/'TRAJECTORIES.npz')['trajectories'];error=float(abs(actual-expected).max());assert error==0.;atomic(ORACLE/'resources/CACHED_GENERATOR_GATE.json',dict(status='PASS_NV2_TWO_LIBRARY_CACHED_VERSUS_RAW_GENERATOR',time=stamp(),token=token,candidates=17,noises=5,maximum_trajectory_error=error,ordinary_inputs_only=True),True);print('ORACLE_CACHED_GENERATOR_EXACT_PASS',flush=True)

def smoke():
 from nv2_raw_inference import environment
 environment('oracle_two_generator_DSW');import torch,numpy as np,pickle
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.device_count()==1;gen=Generator();data=read(ROOT/'resources/DATA.json');rows=[]
 for i in data['indices']['TEST'][:2]:
  row=data['rows'][i];raw=pickle.load(open(row['raw_path'],'rb'));f=row['frame_index'];case=dict(index=i,token=row['token'],raw_states=raw[f-3:f+1],images=[str(Path(row['sensor_root'])/raw[f]['cams']['CAM_F0']['data_path'])]);plans,_=gen.generate(case,selected=[0,1,9]);original=np.load(B8/'cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r');double=np.load(B8/'cache/candidates/D_C8_double/TRAJECTORIES.npy',mmap_mode='r');expected=np.array([original[i,0],original[i,1],double[i,1]]);error=float(abs(plans-expected).max());assert error<2e-4;rows.append(dict(index=i,maximum_original_double_trajectory_error=error))
 case=next(c for c in read(ROOT/'resources/NAVHARD_CASES.json')['cases'] if c['synthetic']);plans,inputs=gen.generate(case);assert plans.shape==(17,5,8,3) and np.isfinite(plans).all();save_case(case,plans,inputs)
 atomic(ORACLE/'resources/DSW_GENERATOR_GATE.json',dict(status='PASS_NV2_TWO_LIBRARY_RAW_GENERATOR_DSW',time=stamp(),known_checks=rows,new_synthetic=case['token'],no_CEM=True),True);print('ORACLE_TWO_RAW_DSW_PASS',rows,flush=True)

def save_case(case,plans,inputs):
 import numpy as np
 folder=ORACLE/'navhard_candidates'/case['token'];folder.mkdir(parents=True,exist_ok=True);z,mask,aux,delta=inputs;path=folder/'TRAJECTORIES.npz';tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,trajectories=plans,delta=delta.cpu().numpy())
 os.replace(tmp,path)
 existing=ROOT/'main_no_cem/navhard/interfaces'/(case['token']+'.npz');interface=existing if existing.exists() else folder/'ORDINARY_INTERFACE.npz'
 if not interface.exists():
  with interface.open('xb') as f:np.savez(f,z=z.cpu().numpy(),mask=mask.cpu().numpy(),aux=aux.cpu().numpy())
 d=dict(status='COMPLETE_NV2_TWO_LIBRARY_NAVHARD_CANDIDATES',time=stamp(),token=case['token'],index=case['index'],artifact=ref(path),ordinary_interface=ref(interface),no_CEM=True,native_candidate_batch=1);atomic(folder/'COMPLETE.json',d,True);return d

def worker(a):
 from nv2_raw_inference import environment
 environment('oracle_two_generator/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.device_count()==1;cases=read(ROOT/'resources/NAVHARD_CASES.json')['cases'][a.rank::a.world];cases=cases[:a.limit] if a.limit else cases;out=ORACLE/'generator_workers'/a.scope/f'rank{a.rank:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 gen=CachedGenerator();done=[];begin=time.monotonic()
 for case in cases:
  receipt=ORACLE/'navhard_candidates'/case['token']/'COMPLETE.json'
  if receipt.exists():done.append(read(receipt));continue
  plans,inputs=gen.generate(case);assert np.isfinite(plans).all();done.append(save_case(case,plans,inputs));atomic(out/'LIVE.json',dict(time=stamp(),done=len(done),total=len(cases),seconds=time.monotonic()-begin))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_ORACLE_TWO_GENERATOR_RANK',time=stamp(),tokens=[r['token'] for r in done],scenes=len(done),engineering_only=bool(a.limit)),True);print('ORACLE_TWO_RAW_RANK_DONE',a.rank,len(done),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','cached_smoke','worker']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=96);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);a=p.parse_args();smoke() if a.action=='smoke' else cached_smoke() if a.action=='cached_smoke' else worker(a)
