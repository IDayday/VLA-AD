"""Frozen single-stage selected IL method on independent two-stage navhard observations.

Only input cache construction is shared with earlier evaluations. No old policy,
expert, repaired state, choice or scorer is reused. All outputs remain in batch13.
"""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,pickle,lzma,math
BASE=RUN/'navhard_transfer'
def cases():return read(NV/'resources/NAVHARD_CASES.json')['cases']
def subset(a):return cases()[:2] if a.scope=='DSW' else cases()[:64] if a.scope=='real16' else cases()
def cfg():return read(read(RUN/'workflow/MAIN_SELECTION.json')['representative_config']['path'])
def inputs(case):
 import numpy as np
 token=case['token'];il=read(IL/'predictions/NAVHARD'/token/'COMPLETE.json');old=read(NV/'main_no_cem/navhard/predictions'/token/'COMPLETE.json');assert il['original_unmodified_IL'] and il['source']['type']=='fresh_raw_VLM_and_original_IL';assert sha(il['interface']['path'])==il['interface']['sha256'] and sha(old['interface']['path'])==old['interface']['sha256'];a=np.load(il['interface']['path']);b=np.load(old['interface']['path']);assert np.array_equal(a['aux'],b['aux']);assert a['z'].shape==(1,2800,384) and b['mask'].shape==(1,2800)
 return dict(z=a['z'].copy(),aux=a['aux'].copy(),mask=b['mask'].copy()),dict(own_IL_interface=ref(IL/'predictions/NAVHARD'/token/'COMPLETE.json'),mask_only_from_same_frozen_VLM=old['interface'],no_old_RL_z_or_delta_used=True)
def visual_worker(a):
 environment('IL_navhard_visual/'+a.scope+'/'+str(a.rank),'drivor');check_code();import torch,numpy as np
 from PIL import Image
 from omegaconf import OmegaConf
 from navsim.agents.drivoR.drivor_model import DrivoRModel
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 config=OmegaConf.load('/mnt/yehr_workspace/DrivoR/navsim/planning/script/config/common/agent/drivoR.yaml').config;config.image_backbone.model_weights='/mnt/yehr_workspace/DrivoR/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors';config.lidar_backbone.model_weights=config.image_backbone.model_weights
 model=DrivoRModel(config);sd=torch.load('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth',map_location='cpu',weights_only=False)['state_dict'];model.load_state_dict({k.removeprefix('agent._drivor_model.'):v for k,v in sd.items()},strict=True);model.cuda().eval().requires_grad_(False)
 chosen=subset(a)[a.rank::a.world];mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
 for j,case in enumerate(chosen):
  dest=BASE/'assets'/case['token']
  if (dest/'COMPLETE.json').exists():continue
  data,source=inputs(case);im=Image.open(case['images'][0]).convert('RGB');x=np.transpose((np.asarray(im.resize(tuple(config.image_size)),np.float32)/255.-mean)/std,(2,0,1));dynamic=np.array(case['raw_states'][-1]['ego_dynamic_state'],np.float32);command=np.array(case['raw_states'][-1]['driving_command'],np.float32);ego=np.r_[np.zeros(3,np.float32),dynamic,command][None];assert np.array_equal(data['aux'][0,12:20],np.r_[command,dynamic])
  with torch.inference_mode():scene=model.image_backbone(torch.tensor(x[None,None],device='cuda'),model.scene_embeds[:,:1]).cpu().numpy();encoded=model.hist_encoding(torch.tensor(ego,device='cuda')).cpu().numpy()
  artifact=npz(dest/'SCENE.npz',scene=scene[0],ego=encoded[0,None]);atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_INPUT_ASSETS',time=stamp(),token=case['token'],artifact=artifact,source=source,views='current front only',native_visual_checkpoint='drivor_Nav1_25epochs.pth'),True)
  atomic(BASE/f'assets/workers/{a.scope}/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(chosen)))
 atomic(BASE/f'assets/workers/{a.scope}/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_VISUAL_RANK',time=stamp(),scenes=len(chosen)),True)
def visual_gate():
 check_code();import numpy as np
 for case in cases()[:2]:
  d=read(BASE/'assets'/case['token']/'COMPLETE.json');z=np.load(d['artifact']['path']);assert z['scene'].shape==(16,256) and z['ego'].shape==(1,256) and all(np.isfinite(z[k]).all() for k in z.files)
 atomic(BASE/'VISUAL_DSW_GATE.json',dict(status='PASS_B13_IL_NAVHARD_NATIVE_FRONT_INPUTS_DSW',time=stamp(),own_IL_interface=True,same_VLM_mask_only_reused=True,no_policy_or_labels_read=True),True)
def full_gate(a):
 check_code();import numpy as np
 for case in subset(a):
  t=case['token'];scene=read(BASE/'assets'/t/'COMPLETE.json');z=np.load(scene['artifact']['path']);assert z['scene'].shape==(16,256) and z['ego'].shape==(1,256)
  if a.kind=='generate':
   choice=read(BASE/'choices'/t/'COMPLETE.json');s=np.load(choice['artifact']['path']);assert choice['choice']==int(s['scores'].argmax()) and np.isfinite(s['scores']).all();d=read(BASE/'predictions'/t/'COMPLETE.json');assert d['choice']==choice['choice'] and d['Base_native_replay_max_error']<2e-4;plans=np.load(d['artifact']['path'])['trajectories'];assert plans.shape==(5,8,3) and np.isfinite(plans).all()
 atomic(BASE/f'{a.scope}_{a.kind}_GATE.json',dict(status='PASS_B13_IL_NAVHARD_CHAIN_GATE',time=stamp(),scenes=len(subset(a)),scope=a.scope,kind=a.kind,inputs_current_single_front=True,no_navhard_model_selection=True),True)
def auxiliary(a):
 environment('IL_navhard_A/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 from b13_il_core import make_model
 from b13_il_library import Bank
 from b10_driver_teacher import random_stream
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;c=cfg();model=make_model(c).cuda().eval().requires_grad_(False);weights=Path(c['workflow_root'])/'runs'/c['name']/'formal/epoch4/weights.pt';model.bridge.load_state_dict(torch.load(weights,map_location='cuda',weights_only=False)['bridge']);bank=Bank(c['K'],-1);slots=read(RUN/f'library_search/v1/K{c["K"]}/BANK_SELECTION_CANONICAL.json')['slots'];chosen=subset(a)[a.rank::a.world]
 for j,case in enumerate(chosen):
  dest=BASE/'auxiliary'/case['token']
  if (dest/'COMPLETE.json').exists():continue
  values,source=inputs(case);z=torch.tensor(values['z'],device='cuda');mask=torch.tensor(values['mask'],device='cuda');aux=torch.tensor(values['aux'],device='cuda');mean=z[0,mask[0]].mean(0).cpu().numpy();delta=bank.shifts(mean,c['lambda_fixed'])[slots];initial,draws=random_stream(case['token']);probe=torch.cat([initial,*draws],0)[None]
  with torch.inference_mode():prediction=model(dict(z=z,mask=mask,aux=aux,delta=torch.tensor(delta[None],device='cuda'),probe=probe))['trajectory'][0].cpu().numpy()
  artifact=npz(dest/'PREDICTION.npz',prediction=prediction,delta=delta);atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_AUXILIARY',time=stamp(),token=case['token'],artifact=artifact,model=ref(weights),source=source,no_NAVHARD_training_or_selection=True),True);atomic(BASE/f'auxiliary/workers/{a.scope}/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(chosen)))
 atomic(BASE/f'auxiliary/workers/{a.scope}/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_AUXILIARY_RANK',time=stamp(),scenes=len(chosen)),True)
def choose(a):
 environment('IL_navhard_choice/'+a.scope,'drivor');check_code();import numpy as np,torch
 from b8s2_model_v1 import native_parts,KEYS
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;c=cfg();selection=read(RUN/'workflow/MAIN_SELECTION.json');name=c['name'];done=read(RUN/'workflow/scorers'/name/'formal/COMPLETE.json');p=RUN/'workflow/scorers'/name/f'formal/epoch{done["main_epoch"]}/weights.pt';saved=torch.load(p,map_location='cuda',weights_only=False);parts,_=native_parts();parts.cuda().eval().requires_grad_(False);parts['attention'].load_state_dict(saved['attention']);parts['heads'].load_state_dict(saved['heads']);chosen=subset(a)
 for st in range(0,len(chosen),32):
  batch=chosen[st:st+32];pred=[];sc=[];eg=[]
  for case in batch:
   pred.append(np.load(read(BASE/'auxiliary'/case['token']/'COMPLETE.json')['artifact']['path'])['prediction']);z=np.load(read(BASE/'assets'/case['token']/'COMPLETE.json')['artifact']['path']);sc.append(z['scene']);eg.append(z['ego'])
  with torch.inference_mode():
   q=parts['position'](torch.tensor(np.stack(pred),device='cuda').flatten(2));h=parts['attention'](q,torch.tensor(np.stack(sc),device='cuda'))+torch.tensor(np.stack(eg),device='cuda');logits=torch.stack([parts['heads'][k](h).squeeze(-1) for k in KEYS],-1);nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1);scores=10*nc+13*dac+6*ddc+torch.logsumexp(torch.stack([ttc+math.log(14),ep+math.log(15),hc+math.log(2)],-1),-1)-math.log(31);scores=scores.cpu().numpy();logits=logits.cpu().numpy()
  for j,case in enumerate(batch):
   dest=BASE/'choices'/case['token']
   if (dest/'COMPLETE.json').exists():
    old=read(dest/'COMPLETE.json');previous=np.load(old['artifact']['path']);assert old['choice']==int(scores[j].argmax()) and abs(previous['scores']-scores[j]).max()<1e-3;continue
   artifact=npz(dest/'CHOICE.npz',scores=scores[j],component_logits=logits[j],choice=np.array(scores[j].argmax()));atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_FIXED_CHOICE',time=stamp(),token=case['token'],choice=int(scores[j].argmax()),artifact=artifact,scorer=ref(p),single_stage_selection=ref(RUN/'workflow/MAIN_SELECTION.json'),joint_candidates=True,fixed_choice_all_noises=True),True)
 atomic(BASE/f'choices/{a.scope}/COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_ALL_CHOICES',time=stamp(),scenes=len(chosen)),True)
def generate(a):
 environment('IL_navhard_final/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 from b13_il_library import head
 from b10_driver_teacher import sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;model=head();chosen=subset(a)[a.rank::a.world]
 for j,case in enumerate(chosen):
  dest=BASE/'predictions'/case['token']
  if (dest/'COMPLETE.json').exists():continue
  c=read(BASE/'choices'/case['token']/'COMPLETE.json');choice=c['choice'];values,source=inputs(case);z=torch.tensor(values['z'],device='cuda');mask=torch.tensor(values['mask'],device='cuda');aux=torch.tensor(values['aux'],device='cuda');delta=np.load(read(BASE/'auxiliary'/case['token']/'COMPLETE.json')['artifact']['path'])['delta'][choice];baseline=np.load(read(IL/'predictions/NAVHARD'/case['token']/'COMPLETE.json')['artifact']['path'])['trajectories']
  with torch.inference_mode():
   replay=sample_chain(model,z,aux,case['token'])[1].cpu().numpy();error=float(abs(replay-baseline[0]).max());assert error<2e-4,(case['token'],error)
   edited=z+mask[:,:,None].float()*torch.tensor(delta,device='cuda')[None,None];plans=baseline.copy() if choice==0 else np.stack([sample_chain(model,edited,aux,case['token'],noise=n)[1].cpu().numpy() for n in range(5)])
  artifact=npz(dest/'TRAJECTORIES.npz',trajectories=plans);atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_SELECTED_ORIGINAL_G',time=stamp(),token=case['token'],choice=choice,artifact=artifact,Base_native_replay_max_error=error,auxiliary_not_reused_as_final_prefix=True,only_selected_actual_branch_generated=True),True)
 atomic(BASE/f'predictions/workers/{a.scope}/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_GENERATION_RANK',time=stamp(),scenes=len(chosen)),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=BASE/f'launches/{a.kind}/{a.scope}';out.mkdir(parents=True,exist_ok=True);children=[]
 for r,device in enumerate(devices):
  log=(out/f'rank{r:02d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),a.kind,'--rank',str(r),'--world','16','--scope',a.scope];child=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,r))
 errors=[]
 for child,log,r in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=r,returncode=rc))
 assert not errors,errors;atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_GPU_POOL',time=stamp(),kind=a.kind,scope=a.scope),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['visual_worker','visual_gate','full_gate','auxiliary','choose','generate','pool']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--scope',default='formal');p.add_argument('--kind',choices=['visual_worker','auxiliary','generate']);a=p.parse_args();visual_gate() if a.action=='visual_gate' else globals()[a.action](a)
