"""Exact pre-projector inputs for one native-recipe expanded-data RL continuation."""
from b13_common import *
import argparse,concurrent.futures,collections
BASE=ROOT/'stage5_synthetic_rl/native_recipe'

def prepare():
 check_code();meta=read(NV/'resources/DATA.json');syn=read(ROOT/'stage5_synthetic_rl/resources/source_v2/DATA32.json')['TRAIN'];train=set(meta['indices']['TRAIN']);bytoken={meta['rows'][i]['token']:meta['rows'][i] for i in train};rows=[]
 for i in meta['indices']['TRAIN']:rows.append(dict(meta['rows'][i],domain='REAL_REPLAY',identity='REAL|'+meta['rows'][i]['token']))
 for row in syn:
  assert row['source_token'] in bytoken;rows.append(dict(row,domain='SYNTHETIC',identity='SYN|'+row['sample_id'],session=bytoken[row['source_token']]['session']))
 assert len(rows)==118581 and len({r['identity'] for r in rows})==len(rows)
 atomic(BASE/'DATA.json',dict(status='READY_B13_NATIVE_EXPANDED_DATA',time=stamp(),rows=rows,real_scenes=85813,synthetic_scenes=32768,source=ref(ROOT/'stage5_synthetic_rl/resources/source_v2/DATA32.json'),sampling='natural equal scene probability on concatenated TRAIN, no outcome balancing',evaluation='unchanged real TUNE/TEST; separate synthetic proxy',real_and_synthetic_same_source_share_session=True),True)

def synthetic_folder(row):return BASE/'inputs/synthetic/cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]

class Inputs:
 def __init__(self):
  self.real_cases=None
 def one(self,row):
  import numpy as np,torch
  if row['domain']=='REAL_REPLAY':
   from b13_il_post_cache import fetch,S8
   if self.real_cases is None:self.real_cases=read(S8/'manifests/CASES.json')['cases']
   h,mask,aux=fetch(row['global_index'],self.real_cases);return dict(hidden=h.numpy(),mask=mask,aux=aux)
  p=read(synthetic_folder(row)/'COMPLETE.json');hidden=np.load(p['hidden']['path']);h=torch.from_numpy(hidden.copy()).view(torch.bfloat16).float().numpy() if hidden.dtype==np.uint16 else np.asarray(hidden,np.float32)
  with np.load(p['small']['path']) as z:return dict(hidden=h,mask=z['mask'].copy(),aux=z['aux'].copy(),GT=z['GT'].copy())

class Encoder:
 def __init__(self):
  import torch
  from b13_syn_rl_input import RawEncoder
  self.encoder=RawEncoder();self.hidden=None
  def capture(module,args):
   if args[0].shape[-1]==1536:self.hidden=args[0].detach().cpu().float().numpy().copy()
  self.hook=self.encoder.head.feature_encoder.register_forward_pre_hook(capture)
 def one(self,row,strict=False):
  import torch,numpy as np
  from b13_syn_rl_input import raw_features,case_folder
  from navsim.common.dataclasses import Scene,SensorConfig
  folder=synthetic_folder(row)
  if (folder/'COMPLETE.json').exists():return
  pack=raw_features(row);self.hidden=None;values,identity=self.encoder.encode(row,pack=pack,strict=strict);assert self.hidden is not None;h=self.hidden[0];assert h.ndim==2 and h.shape[-1]==1536 and np.isfinite(h).all()
  old=read(case_folder(row)/'COMPLETE.json');original=np.load(old['result']['path']);assert identity['token']==old['identity']['token'];assert np.array_equal(values['mask'],original['mask']) and np.array_equal(values['aux'],original['aux']);error_z=float(abs(values['z']-original['z']).max());error_plan=float(abs(values['base_plan']-original['base_plan']).max());assert error_z<1e-6 and error_plan<2e-4,(row['sample_id'],error_z,error_plan)
  fp=torch.from_numpy(h);bf=fp.to(torch.bfloat16);compact=torch.equal(bf.float(),fp);array=bf.view(torch.uint16).numpy() if compact else h;folder.mkdir(parents=True,exist_ok=True);path=folder/'hidden.npy';assert not path.exists();tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:np.save(f,array)
  os.link(tmp,path);tmp.unlink();scene=Scene.from_scene_dict_list(pack[1][:12],Path(row['sensor_root']),4,8,SensorConfig.build_no_sensors());target=np.asarray(scene.get_future_trajectory(8).poses,np.float32);assert target.shape==(8,3) and np.isfinite(target).all();small=npz(folder/'SMALL.npz',aux=values['aux'],mask=values['mask'],GT=target)
  atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_NATIVE_SYN_PRE1536',time=stamp(),sample_id=row['sample_id'],identity=identity,hidden=ref(path),encoding='exact_bfloat16_bits' if compact else 'exact_float32',shape=list(h.shape),small=small,old_raw_validated_input=ref(case_folder(row)/'COMPLETE.json'),maximum_post384_error=error_z,maximum_original_Base_plan_error=error_plan,not_a_post384_training_cache=True),True)

def worker(a):
 environment(f'native_pre1536/{a.scope}/{a.rank}');check_code();import torch
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;rows=[r for r in read(BASE/'DATA.json')['rows'] if r['domain']=='SYNTHETIC'];rows=rows[:1] if a.scope=='DSW' else rows[:16] if a.scope=='real16' else rows;rows=rows[a.rank::a.world];model=Encoder();folder=BASE/'inputs'/a.scope/f'workers/{a.rank:03d}';start=time.monotonic()
 for j,row in enumerate(rows):
  model.one(row,strict=a.scope=='DSW');atomic(folder/'LIVE.json',dict(time=stamp(),done=j+1,total=len(rows),seconds=time.monotonic()-start))
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_NATIVE_PRE1536_RANK',time=stamp(),scenes=len(rows),scope=a.scope),True)
 if a.scope=='DSW':atomic(BASE/'inputs/DSW_GATE.json',dict(status='PASS_B13_NATIVE_PRE1536_DSW',time=stamp(),raw_official_backbone_parity=True,old_raw_input_parity=True),True)

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/f'inputs/{a.scope}/pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j,device in enumerate(devices):
  rank=a.pool*16+j;log=(folder/f'rank{rank:03d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,rank))
 errors=[]
 for p,log,rank in children:
  rc=p.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_NATIVE_PRE1536_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)

def audit(a):
 check_code();import numpy as np
 rows=[r for r in read(BASE/'DATA.json')['rows'] if r['domain']=='SYNTHETIC'];rows=rows[:16] if a.scope=='real16' else rows
 for row in rows:
  d=read(synthetic_folder(row)/'COMPLETE.json');assert d['sample_id']==row['sample_id'] and d['shape'][-1]==1536 and d['maximum_post384_error']<1e-6 and d['maximum_original_Base_plan_error']<2e-4
  if a.scope=='real16':
   value=Inputs().one(row);assert np.isfinite(value['hidden']).all() and value['hidden'].shape[0]==len(value['mask'])
 path=BASE/('inputs/REAL16_GATE.json' if a.scope=='real16' else 'inputs/COMPLETE.json');atomic(path,dict(status='PASS_B13_NATIVE_PRE1536_REAL16' if a.scope=='real16' else 'COMPLETE_B13_NATIVE_PRE1536_ALL_SYNTHETIC',time=stamp(),scenes=len(rows),VLM_frozen=True,projector_can_receive_gradients=True,one_VLM_process_per_GPU=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','audit']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'audit':lambda:audit(a)}[a.action]()
