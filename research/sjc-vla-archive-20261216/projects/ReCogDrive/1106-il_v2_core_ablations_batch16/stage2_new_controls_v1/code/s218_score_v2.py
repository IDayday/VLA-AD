"""Two matched eight-head F trainings; frozen A3, actual G5 labels and policy EC."""
from pathlib import Path
import sys
B16=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(B16/'frozen/train_v1'))
from b13_common import *
import argparse,copy,math
N=B16/'stage2_new_controls_v1';OUT=N/'S218_v2_component_alignment'
NEW_KEYS=['traffic_light_compliance','lane_keeping']

def proxies(logits):
 import torch
 nc,dac,ttc,ep,ddc,hc,tlc,lk=torch.nn.functional.logsigmoid(logits).unbind(-1)
 s6=10*nc+13*dac+6*ddc+torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
 q8=nc+dac+ddc+tlc+torch.logsumexp(torch.stack([ep+math.log(5.),ttc+math.log(5.),lk+math.log(2.),hc+math.log(2.)],-1),-1)-math.log(14.)
 return s6,q8

def model_hash(module):
 h=hashlib.sha256()
 for key,value in sorted(module.state_dict().items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
 return h.hexdigest()

def main(a):
 environment('S218/'+a.mode+'/'+a.scope,'drivor')
 import numpy as np,torch,torch.distributed as dist
 from torch.nn.parallel import DistributedDataParallel as DDP
 from b8s2_model_v1 import native_parts,KEYS
 from b13_v2_policy_math import compose
 torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(a.seed)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 dist.init_process_group('nccl',rank=a.rank,world_size=a.world);primary=a.rank==0
 assert a.mode in ['AUX8','JOINT8'];assert a.world==16 or bool(a.steps)
 baseline=read(B16/'resources/NEW_BASELINE.json');scope=read(OUT/'EXECUTION_SCOPE_V1.json')
 assert scope['baseline']==ref(B16/'resources/NEW_BASELINE.json')
 for key in ['auxiliary','scorer','feedback']:assert ref(baseline[key]['path'])==baseline[key]
 main_f=Path(baseline['scorer']['path']).parents[1];init=read(main_f/'INITIALIZATION.json')
 prediction=read(init['behavior_prediction']['path']);assert ref(init['behavior_prediction']['path'])==init['behavior_prediction']
 proof=read(baseline['feedback']['path']);paths=proof['arrays'];meta=read(NV/'resources/DATA.json')
 components=np.load(paths['components'],mmap_mode='r');marginal=np.load(paths['conditional_marginal'],mmap_mode='r')
 target=np.asarray(components.mean(2),np.float32);truth=np.asarray(marginal.mean(2)/100,np.float32)
 train=np.asarray(meta['indices']['TRAIN']);engineering=bool(a.steps)
 if engineering:
  fixture=read(OUT/'engineering/PILOT_LABELS_V1.json');assert fixture['engineering_only']
  assert ref(fixture['arrays']['path'])==fixture['arrays'];pilot=np.load(fixture['arrays']['path'])
  train=pilot['indices']
  assert set(train.tolist()).issubset(set(meta['indices']['TRAIN']))
  extra=np.full((115434,33,2),np.nan,np.float32);extra_mask=np.zeros(extra.shape,bool)
  extra[train]=pilot['labels'];extra_mask[train]=pilot['valid']
  means=np.asarray([extra[train,:,h][extra_mask[train,:,h]].mean() for h in range(2)])
  label_ref=ref(OUT/'engineering/PILOT_LABELS_V1.json')
 else:
  labels=read(OUT/'labels_v2/merged/COMPLETE.json');assert labels['baseline']==scope['baseline']
  extra=np.load(labels['mean5'],mmap_mode='r');extra_mask=np.load(labels['mean5_valid'],mmap_mode='r')
  means=np.asarray([v['raw_TRAIN_mean'] for v in labels['priors']]);label_ref=ref(OUT/'labels_v2/merged/COMPLETE.json')
 parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
 assert init['native_DrivoR']==ref('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth')
 original_hashes={k:model_hash(parts[k]) for k in parts};old_head_hashes={k:model_hash(parts['heads'][k]) for k in KEYS}
 rng_before=torch.get_rng_state().clone();cuda_before=torch.cuda.get_rng_state().clone()
 with torch.random.fork_rng(devices=[0]):
  torch.manual_seed(a.seed+218000)
  for h,key in enumerate(NEW_KEYS):
   head=copy.deepcopy(parts['heads'][KEYS[0]])
   for layer in head.modules():
    if isinstance(layer,torch.nn.Linear):layer.reset_parameters()
   last=[layer for layer in head.modules() if isinstance(layer,torch.nn.Linear)][-1]
   p=float(np.clip(means[h],1e-4,1-1e-4))
   with torch.no_grad():last.weight.zero_();last.bias.fill_(math.log(p/(1-p)))
   parts['heads'][key]=head
 assert torch.equal(rng_before,torch.get_rng_state()) and torch.equal(cuda_before,torch.cuda.get_rng_state())
 assert original_hashes['attention']==model_hash(parts['attention'])
 assert old_head_hashes=={k:model_hash(parts['heads'][k]) for k in KEYS}
 assert original_hashes['position']==model_hash(parts['position']) and original_hashes['ego']==model_hash(parts['ego'])
 parts.eval();attention=parts['attention'];heads=parts['heads'];attention.requires_grad_(True);heads.requires_grad_(True)
 cache=np.load(prediction['result']['path']);assert np.array_equal(cache['indices'],np.arange(115434));K=33
 all_trajectories=cache['trajectories'];print('S218_TRUE_A3_TRAJECTORIES_LOADED_ONCE',all_trajectories.shape,flush=True)
 with torch.no_grad():
  xq=torch.cat([parts['position'](torch.tensor(all_trajectories[j:j+256],device='cuda').flatten(2)).detach() for j in range(0,115434,256)])
 s8=W/'1028-drivor_trajectory_selection_batch8/stage2';scene=torch.tensor(np.array(np.load(s8/'cache/native_scene_v1/scene.npy',mmap_mode='r')[:,:16]),device='cuda')
 ego=torch.tensor(np.array(np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r')),device='cuda')
 yt=torch.tensor(target,device='cuda');rt=torch.tensor(truth,device='cuda');et=torch.tensor(np.nan_to_num(np.asarray(extra),nan=0.),device='cuda')
 mt=torch.tensor(np.asarray(extra_mask).copy(),device='cuda');left,right=torch.triu_indices(K,K,1,device='cuda')
 # Match the original pair_scale on the complete TRAIN even in an engineering run.
 real_train=np.asarray(meta['indices']['TRAIN']);pair_scale=max(1e-5,float((rt[real_train][:,left]-rt[real_train][:,right]).abs().sum(1).mean()))
 parameters=list(attention.parameters())+list(heads.parameters())
 optimizer=torch.optim.AdamW([dict(params=list(attention.parameters()),lr=1e-5,ratio=1/3),dict(params=list(heads.parameters()),lr=3e-5,ratio=1.)],weight_decay=.0001)
 terms=np.load(paths['terms'],mmap_mode='r');edges=np.load(paths['edge'],mmap_mode='r');previous=np.load(proof['previous']);policy_cache={}
 run=OUT/'workflow/scorers'/f'{a.mode}_S{a.seed}'/a.scope;run.mkdir(parents=True,exist_ok=True)
 if (run/'COMPLETE.json').exists():raise RuntimeError('Preserve prior completed run; do not overwrite')
 frozen={k:model_hash(parts[k]) for k in ['position','ego']}
 if primary:atomic(run/'INITIALIZATION.json',dict(time=stamp(),baseline=scope['baseline'],mode=a.mode,seed=a.seed,
  native_DrivoR=init['native_DrivoR'],original_module_hashes=original_hashes,old_head_hashes=old_head_hashes,frozen_hashes=frozen,
  old_modules_preserved_before_training=True,new_head_initialization_did_not_advance_original_RNG=True,
  new_TRAIN_means=means.tolist(),new_head_last_weight_zero=True,labels=label_ref,
  behavior_prediction=init['behavior_prediction'],A3=baseline['auxiliary'],feedback=baseline['feedback'],
  new_keys=NEW_KEYS,old_keys=KEYS,old_components=['NC','DAC','TTC','EP','DDC','HC'],
  real_only=True,current_front_only=True,no_A3_training=True,no_extra_G_calls=True,
  engineering_only=engineering,extra_loss_coefficient=1/3,old_loss_undiluted=True,pair_scale=pair_scale),True)
 class Joint(torch.nn.Module):
  def __init__(self):super().__init__();self.attention=attention;self.heads=heads
  def forward(self,ii):
   tokens=self.attention(xq[ii],scene[ii])+ego[ii]
   logits=torch.stack([self.heads[k](tokens).squeeze(-1) for k in KEYS+NEW_KEYS],-1)
   s6,q8=proxies(logits);return logits,s6,q8
 joint=Joint();ddp=DDP(joint,device_ids=[0],broadcast_buffers=False)
 def forward(ii):return ddp(ii) if torch.is_grad_enabled() else joint(ii)
 def evaluate(epoch,pop):
  ix=train if engineering else np.asarray(meta['indices'][pop]);logit_chunks=[];scores6=[];scores8=[]
  with torch.inference_mode():
   for j in range(0,len(ix),128):
    logits,s6,q8=forward(torch.tensor(ix[j:j+128],device='cuda'));logit_chunks.append(logits.cpu().numpy());scores6.append(s6.cpu().numpy());scores8.append(q8.cpu().numpy())
  if pop not in policy_cache:
   lookup={int(i):j for j,i in enumerate(ix)};prev=np.asarray([lookup.get(int(previous[i]),-1) for i in ix]);policy_cache[pop]=(np.asarray(terms[ix]),np.asarray(edges[ix]),prev)
  t,edge,p=policy_cache[pop];base=compose(t,edge,p,np.zeros(len(ix),np.int64));evaluations={}
  for readout,scores in [('S6',np.concatenate(scores6)),('Q8',np.concatenate(scores8))]:
   folder=run/f'epoch{epoch}/evaluation'/readout/pop
   if (folder/'COMPLETE.json').exists():evaluations[readout]=read(folder/'COMPLETE.json');continue
   choice=scores.argmax(1);selected=compose(t,edge,p,choice)
   result=npz(folder/'RESULTS.npz',indices=ix,scores=scores,component_logits=np.concatenate(logit_chunks),choice=choice,selected_per_noise=selected,Base_per_noise=base)
   d=dict(status='COMPLETE_S218_ORDINARY_POLICY_EVALUATION',time=stamp(),population=pop,scenes=len(ix),
    ePDMS=float(selected.mean()),Base_ePDMS=float(base.mean()),delta=float((selected-base).mean()),
    per_noise_ePDMS=selected.mean(0).tolist(),epoch=epoch,readout=readout,result=result,
    choice_fixed_for_S0_S4=True,ordinary=True,single_front=True,exact_selected_policy_EC=True,
    engineering_only=engineering,extra_true_labels_not_deployment_inputs=True)
   atomic(folder/'COMPLETE.json',d,True);evaluations[readout]=d
  return evaluations
 def save(epoch):
  path=run/f'epoch{epoch}/weights.pt';path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists();tmp=path.with_suffix('.tmp')
  torch.save(dict(attention={k:v.detach().cpu() for k,v in attention.state_dict().items()},
   heads={k:v.detach().cpu() for k,v in heads.state_dict().items()},optimizer=optimizer.state_dict(),
   config=dict(mode=a.mode,seed=a.seed,new_keys=NEW_KEYS,scope=a.scope)),tmp);os.link(tmp,path);tmp.unlink()
 if primary:save(0);evaluate(0,'TUNE')
 dist.barrier();steps_per_epoch=1341;total=5364;gradient_audit=None
 for epoch in range(1,5):
  order=train[np.random.default_rng(a.seed+epoch).permutation(len(train))]
  if engineering:order=np.resize(order,a.steps*64)
  start=time.monotonic();trace=[]
  for step,j in enumerate(range(0,len(order),64)):
   global_ids=order[j:j+64];valid_count=len(global_ids);padded=np.r_[global_ids,np.repeat(global_ids[0],(-valid_count)%a.world)]
   local=padded[a.rank::a.world];valid=torch.tensor(np.arange(len(local))*a.world+a.rank<valid_count,device='cuda');ii=torch.tensor(local,device='cuda')
   optimizer.zero_grad(set_to_none=True);logits,s6,q8=forward(ii)
   old_bce=torch.nn.functional.binary_cross_entropy_with_logits(logits[...,:6],yt[ii],reduction='none').mean((1,2))
   extra_raw=torch.nn.functional.binary_cross_entropy_with_logits(logits[...,6:],et[ii],reduction='none')
   count=mt[ii].sum((1,2));new_bce=(extra_raw*mt[ii]).sum((1,2))/count.clamp(min=1)
   scores=s6 if a.mode=='AUX8' else q8;gap=rt[ii][:,left]-rt[ii][:,right]
   ranking=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/pair_scale
   loss=((old_bce+new_bce/3+ranking)*valid).sum()*a.world/valid_count;loss.backward()
   if primary and gradient_audit is None:
    gradient_audit={k:float(sum(p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None).sqrt()) for k,module in [('attention',attention)]+[(key,heads[key]) for key in KEYS+NEW_KEYS]}
    assert all(np.isfinite(v) for v in gradient_audit.values())
   gradient=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
   lr=3e-5*(.1+.9*.5*(1+math.cos(math.pi*((epoch-1)*steps_per_epoch+step)/total)))
   for group in optimizer.param_groups:group['lr']=lr*group['ratio']
   optimizer.step()
   if primary and step%100==0:
    trace.append(dict(step=step,loss=float(loss),old_component=float(old_bce.mean()),new_component=float(new_bce.mean()),ranking=float(ranking.mean()),gradient=float(gradient)))
    atomic(run/'LIVE.json',dict(time=stamp(),epoch=epoch,seconds=time.monotonic()-start,**trace[-1]))
  assert frozen=={k:model_hash(parts[k]) for k in frozen}
  digest=model_hash(joint);hashes=[None]*a.world;dist.all_gather_object(hashes,digest);assert len(set(hashes))==1
  if primary:
   save(epoch);atomic(run/f'epoch{epoch}/COMPLETE.json',dict(status='COMPLETE_S218_SCORER_EPOCH',time=stamp(),
    exposed=len(order),trace=trace,distributed_world=a.world,all_rank_weights_equal=True,gradient_audit=gradient_audit,
    formal_updates=0 if engineering else epoch*1341,original_position_and_ego_frozen=True),True);evaluate(epoch,'TUNE')
  dist.barrier()
 if primary:
  ranking_readout='S6' if a.mode=='AUX8' else 'Q8'
  curves=[read(run/f'epoch{e}/evaluation'/ranking_readout/'TUNE/COMPLETE.json') for e in range(5)]
  best=max(curves,key=lambda d:(d['ePDMS'],-d['epoch']))
  atomic(run/'SELECTION.json',dict(epoch=best['epoch'],TUNE_ePDMS=best['ePDMS'],readout=ranking_readout,
   R2_forced_to_R1_epoch=a.mode=='AUX8',uses_TEST=False),True)
  for epoch in sorted({best['epoch'],4}):
   state=torch.load(run/f'epoch{epoch}/weights.pt',map_location='cuda',weights_only=False)
   attention.load_state_dict(state['attention']);heads.load_state_dict(state['heads']);evaluate(epoch,'TEST')
   if epoch==best['epoch']:evaluate(epoch,'TRAIN')
  atomic(run/'COMPLETE.json',dict(status='COMPLETE_S218_MATCHED_EIGHT_HEAD_F',time=stamp(),mode=a.mode,
   seed=a.seed,main_epoch=best['epoch'],selection=ref(run/'SELECTION.json'),initialization=ref(run/'INITIALIZATION.json'),
   engineering_only=engineering,distributed_world=a.world,updates=0 if engineering else 5364,
   no_A3_training=True,old_six_head_loss_unchanged=True,all_populations_evaluated=not engineering),True)
 dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['AUX8','JOINT8'],required=True)
 p.add_argument('--seed',type=int,default=20261027);p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0)
 p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);main(p.parse_args())
