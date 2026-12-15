"""Reusable original DrivoR current-front features, no labels or Base-dependent weights."""
from b13_common import *
import argparse,pickle,concurrent.futures
BASE=ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/shared_synthetic_front'
CHECKPOINT=Path('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth')

def folder(row):return BASE/'cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]

def worker(a):
 environment('mixed_synthetic_visual/'+a.scope+'/'+str(a.rank),'drivor');check_code();import torch,numpy as np
 from PIL import Image
 from omegaconf import OmegaConf
 from navsim.agents.drivoR.drivor_model import DrivoRModel
 from b13_native_inputs import synthetic_folder
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;rows=[r for r in read(ROOT/'stage5_synthetic_rl/native_recipe/DATA.json')['rows'] if r['domain']=='SYNTHETIC'];rows=rows[:2] if a.scope=='DSW' else rows[:64] if a.scope=='real16' else rows;rows=rows[a.rank::a.world];config=OmegaConf.load('/mnt/yehr_workspace/DrivoR/navsim/planning/script/config/common/agent/drivoR.yaml').config;config.image_backbone.model_weights='/mnt/yehr_workspace/DrivoR/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors';config.lidar_backbone.model_weights=config.image_backbone.model_weights;model=DrivoRModel(config);state=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['state_dict'];model.load_state_dict({k.removeprefix('agent._drivor_model.'):v for k,v in state.items()},strict=True);model=model.cuda().eval().requires_grad_(False);identity=ref(CHECKPOINT);mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32);begin=time.monotonic()
 def load(row):
  frames=pickle.loads(Path(row['raw_path']).read_bytes());frame=frames[3];path=Path(row['sensor_root'])/frame['cams']['CAM_F0']['data_path'];image=Image.open(path).convert('RGB');x=np.transpose((np.asarray(image.resize(tuple(config.image_size)),np.float32)/255.-mean)/std,(2,0,1));dynamic=np.array(frame['ego_dynamic_state'],np.float32);command=np.array(frame['driving_command'],np.float32);ego=np.r_[np.zeros(3,np.float32),dynamic,command];receipt=read(synthetic_folder(row)/'COMPLETE.json');small=np.load(receipt['small']['path']);assert np.array_equal(small['aux'][12:20],np.r_[command,dynamic]);return x,ego,str(path),frame['token']
 with concurrent.futures.ThreadPoolExecutor(1) as prefetch:
  pending=prefetch.submit(load,rows[0]) if rows else None
  for j,row in enumerate(rows):
   x,ego,path,token=pending.result()
   if j+1<len(rows):pending=prefetch.submit(load,rows[j+1])
   dest=folder(row)
   if (dest/'COMPLETE.json').exists():assert read(dest/'COMPLETE.json')['checkpoint']==identity;continue
   with torch.inference_mode():scene=model.image_backbone(torch.tensor(x[None,None],device='cuda'),model.scene_embeds[:,:1]).cpu().numpy();encoded=model.hist_encoding(torch.tensor(ego[None],device='cuda')).cpu().numpy()
   assert scene.shape==(1,16,256) and encoded.shape==(1,256) and np.isfinite(scene).all() and np.isfinite(encoded).all();artifact=npz(dest/'FRONT.npz',scene=scene[0],ego=encoded[0,None]);atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_SYN_NATIVE_FRONT_SCENE',time=stamp(),sample_id=row['sample_id'],token=token,front_image=path,checkpoint=identity,artifact=artifact,view='current front only',scene_independent_of_Base_and_repair_and_labels=True,aux_matches_original_action_condition=True),True);atomic(BASE/f'{a.scope}/workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(rows),seconds=time.monotonic()-begin))
 atomic(BASE/f'{a.scope}/workers/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_SYN_NATIVE_FRONT_RANK',time=stamp(),scenes=len(rows)),True)

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;root=BASE/f'{a.scope}/pools/{a.pool:02d}';root.mkdir(parents=True,exist_ok=True);children=[]
 for j,device in enumerate(devices):
  rank=a.pool*16+j;log=(root/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 errors=[]
 for child,log,rank in children:
  code=child.wait();log.close()
  if code:errors.append(dict(rank=rank,returncode=code))
 assert not errors,errors;atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_SYN_NATIVE_FRONT_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)

def audit(a):
 check_code();import numpy as np
 rows=[r for r in read(ROOT/'stage5_synthetic_rl/native_recipe/DATA.json')['rows'] if r['domain']=='SYNTHETIC'];rows=rows[:2] if a.scope=='DSW' else rows[:64] if a.scope=='real16' else rows
 for row in rows:
  d=read(folder(row)/'COMPLETE.json');z=np.load(d['artifact']['path']);assert d['sample_id']==row['sample_id'] and d['view']=='current front only' and z['scene'].shape==(16,256) and z['ego'].shape==(1,256) and all(np.isfinite(z[k]).all() for k in z.files)
 status={'DSW':'PASS_B13_SYN_NATIVE_FRONT_DSW','real16':'PASS_B13_SYN_NATIVE_FRONT_REAL16','formal':'COMPLETE_B13_SYN_NATIVE_FRONT_ALL'}[a.scope];atomic(BASE/('COMPLETE.json' if a.scope=='formal' else a.scope+'_GATE.json'),dict(status=status,time=stamp(),scenes=len(rows),checkpoint=ref(CHECKPOINT),current_front=True,independent_of_final_RL_Base=True,cache_pool_not_a_training_population=True,final_training_must_intersect_actual_seen_sources=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool','audit']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'worker':lambda:worker(a),'pool':lambda:pool(a),'audit':lambda:audit(a)}[a.action]()
