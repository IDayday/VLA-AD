from nv2_il_common import *
import argparse,pickle,gzip,io

class ILModel:
 def __init__(self,raw=False):
  import torch
  from worker import load_model
  model=read(IL/'resources/MODEL.json');cfg=read(B1/'configs/repair_final_baseline.json');cfg['checkpoint']=model['checkpoint']['path'];cfg['checkpoint_sha256']=model['checkpoint']['sha256'];self.agent,self.identity=load_model(cfg);torch.backends.cudnn.allow_tf32=False;self.identity['tf32']=dict(matmul=torch.backends.cuda.matmul.allow_tf32,cudnn=torch.backends.cudnn.allow_tf32);self.cfg=cfg;self.backbone=None
  if raw:self.load_backbone()
 def load_backbone(self):
  from transformers import AutoModel
  from model.recogdrive_backbone import RecogDriveBackbone
  original=AutoModel.from_pretrained
  def eager(*a,**kw):kw['use_flash_attn']=False;return original(*a,**kw)
  AutoModel.from_pretrained=eager
  self.backbone=RecogDriveBackbone('internvl',self.cfg['vlm'],'cuda').eval().requires_grad_(False);self.backbone.model.language_model.lm_head.forward=lambda x:x
 def cached_features(self,case):
  import torch
  folder=Path(case['feature_dir']);identity=read(folder/'complete.json');assert identity['token']==case['token'] and identity['vlm_sha256']==self.cfg['vlm_sha256']
  if 'execution_protocol_sha256' in identity:assert identity['execution_protocol_sha256']==read(IL/'resources/MODEL.json')['old_protocol']['sha256']
  else:assert identity['protocol_sha256']==self.cfg['cache_protocol_sha256'] and identity['cache_policy_sha256']==self.cfg['cache_policy_sha256']
  blob=retry(lambda:(folder/'internvl_feature.gz').read_bytes());digest=hashlib.sha256(blob).hexdigest();known,_=old_record(case,0,case.get('population','TEST'));assert digest==known['feature_sha256'];features=pickle.loads(gzip.decompress(blob));assert features['last_hidden_state'].ndim==2 and features['last_hidden_state'].shape[-1]==1536
  assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in features.values());assert tuple(features['history_trajectory'].shape)==(4,3) and tuple(features['status_feature'].shape)==(8,) and tuple(features['high_command_one_hot'].shape)==(4,)
  return features,dict(feature_dir=str(folder),feature_sha256=digest,identity=ref(folder/'complete.json'))
 def raw_features(self,case):
  import torch,numpy as np
  from PIL import Image
  from model.utils.internvl_preprocess import load_image
  from b11_e2e_runtime import observations,prepare_vlm
  if self.backbone is None:self.load_backbone()
  front=Image.open(case['images'][0]).convert('RGB');features,aux,_=observations(case);pixels=load_image(np.asarray(front),max_num=12);host,flags=prepare_vlm(self.backbone,features,pixels);inputs={k:v.cuda(non_blocking=True) for k,v in host.items()}
  with torch.no_grad():hidden=self.backbone.model(**inputs,image_flags=flags,use_cache=True,output_hidden_states=False,return_dict=True).logits
  features['last_hidden_state']=hidden[0].float().cpu();return features,aux
 def predict(self,features,token,noises=range(5)):
  import torch,numpy as np
  from common import reseed
  batch={k:v.unsqueeze(0).cuda().float() for k,v in features.items()};plans=[]
  with torch.no_grad(),torch.autocast('cuda',enabled=False):
   for n in noises:reseed(seed(token,n));plans.append(self.agent.forward(dict(batch))['pred_traj'][0].float().cpu().numpy())
  out=np.asarray(plans);assert out.shape==(len(noises),8,3) and np.isfinite(out).all();return out

def smoke():
 environment('DSW_smoke');check_code();import numpy as np,torch
 assert torch.cuda.device_count()==1;torch.set_num_threads(1);m=ILModel();rows=[]
 for case in population_cases('TEST')[:2]:
  features,identity=m.cached_features(case);plans=m.predict(features,case['token']);saved=np.asarray([old_record(case,n)[0]['trajectory'] for n in range(5)],np.float32);error=float(abs(plans-saved).max());assert error<2e-4,(case['token'],error);rows.append(dict(token=case['token'],cache_replay_max_error=error))
 case=population_cases('TEST')[0];raw=pickle.load(open(case['raw_path'],'rb'));f=case['frame_index'];rawcase=dict(case,raw_states=raw[f-3:f+1],images=[str(Path(case['sensor_root'])/raw[f]['cams']['CAM_F0']['data_path'])]);features,aux=m.raw_features(rawcase);actual=m.predict(features,case['token']);saved=np.asarray([old_record(case,n)[0]['trajectory'] for n in range(5)],np.float32);raw_error=float(abs(actual-saved).max());assert raw_error<2e-4,raw_error
 case=next(c for c in population_cases('NAVHARD') if c['synthetic']);features,aux=m.raw_features(case);plans=m.predict(features,case['token'])
 with torch.no_grad():z=m.agent.action_head.feature_encoder(features['last_hidden_state'][None].cuda()).cpu().numpy()
 save_prediction('NAVHARD',case,plans,dict(type='fresh_raw_VLM_and_original_IL',DSW_smoke=True),dict(z=z,aux=aux.numpy()));atomic(IL/'resources/DSW_GPU_GATE.json',dict(status='PASS_NV2_ORIGINAL_IL_DSW',time=stamp(),cached_checks=rows,raw_TEST_max_error=raw_error,new_synthetic=case['token'],runtime=m.identity),True);print('IL_DSW_SMOKE_PASS',rows,raw_error,flush=True)

def worker(a):
 environment('gpu/'+a.population+'/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 assert torch.cuda.device_count()==1;torch.set_num_threads(1);cases=population_cases(a.population)[a.rank::a.world];cases=cases[:a.limit] if a.limit else cases;out=IL/'gpu_workers'/a.population/a.scope/f'rank{a.rank:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 m=ILModel(raw=a.population=='NAVHARD');atomic(out/'RUNTIME.json',m.identity);rows=[];start=time.monotonic()
 for case in cases:
  effective_pop=case.get('population',a.population);receipt=prediction_path(effective_pop,case)/'COMPLETE.json'
  if receipt.exists():rows.append(read(receipt));continue
  if a.population=='NAVHARD':
   features,aux=m.raw_features(case);plans=m.predict(features,case['token'])
   with torch.no_grad():z=m.agent.action_head.feature_encoder(features['last_hidden_state'][None].cuda()).cpu().numpy()
   row=save_prediction(effective_pop,case,plans,dict(type='fresh_raw_VLM_and_original_IL'),dict(z=z,aux=aux.numpy()))
  else:
   features,identity=m.cached_features(case);known,source=old_record(case,0,effective_pop);saved=np.asarray(known['trajectory'],np.float32)
   if a.limit or not rows:
    plans=m.predict(features,case['token']);error=float(abs(plans[0]-saved).max());assert error<2e-4,(case['token'],error)
   else:plans=np.concatenate([saved[None],m.predict(features,case['token'],range(1,5))]);error=0.
   row=save_prediction(effective_pop,case,plans,dict(type='fresh_original_IL_on_verified_frozen_VLM_features',S0_reference=ref(source),S0_max_error=error,S0_reused=not (a.limit or not rows),feature_identity=identity))
  rows.append(row);atomic(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(cases),seconds=time.monotonic()-start))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_ORIGINAL_IL_GPU_RANK',time=stamp(),population=a.population,tokens=[r['token'] for r in rows],scenes=len(rows),engineering_only=bool(a.limit)),True);print('IL_GPU_RANK_COMPLETE',a.population,a.rank,len(rows),flush=True)

def gate():
 setup('IL_real16_gate');check_code();import numpy as np
 rows=[]
 for rank in range(16):
  d=read(IL/f'gpu_workers/TEST/real16/rank{rank:03d}/COMPLETE.json');assert d['engineering_only'] and d['scenes']==1
  for token in d['tokens']:
   r=read(IL/'predictions/TEST'/token/'COMPLETE.json');assert sha(r['artifact']['path'])==r['artifact']['sha256'];z=np.load(r['artifact']['path'])['trajectories'];assert z.shape==(5,8,3) and np.isfinite(z).all();expected=np.asarray([old_record(dict(token=token),n)[0]['trajectory'] for n in range(5)],np.float32);error=float(abs(z-expected).max());assert error<2e-4;rows.append(dict(token=token,S0_error=r['source']['S0_max_error'],S0_S4_max_error=error))
 assert read(IL/'resources/DSW_GPU_GATE.json')['status']=='PASS_NV2_ORIGINAL_IL_DSW';atomic(IL/'resources/REAL_GPU_GATE.json',dict(status='PASS_NV2_ORIGINAL_IL_REAL16',time=stamp(),rows=rows),True);print('IL_REAL16_GATE_PASS',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker','gate']);p.add_argument('--population',default='NAVHARD');p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=96);p.add_argument('--limit',type=int,default=0);a=p.parse_args();{'smoke':smoke,'worker':lambda:worker(a),'gate':gate}[a.action]()
