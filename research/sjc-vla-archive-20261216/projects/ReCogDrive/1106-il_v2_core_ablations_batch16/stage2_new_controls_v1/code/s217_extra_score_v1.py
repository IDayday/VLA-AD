from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"frozen/train_v1"))
"""Same single-front six-head scorer recipe, evaluated with exact mixed-policy v2 EC."""
from b13_common import *
import argparse,math
def main(a):
 cfg=read(a.config);environment('IL_score/'+cfg['name']+'/'+a.scope,'drivor');check_code();import numpy as np,torch
 from b8s2_model_v1 import native_parts,KEYS
 from b13_v2_policy_math import compose
 torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(cfg['seed']);import torch.distributed as dist
 from torch.nn.parallel import DistributedDataParallel as DDP
 dist.init_process_group('nccl',rank=a.rank,world_size=a.world);primary=a.rank==0
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;workflow=Path(cfg['workflow_root']);run=workflow/'scorers'/cfg['name']/a.scope
 if (run/'COMPLETE.json').exists():return
 proof=read(cfg['feedback']);paths=proof['arrays'];components=np.load(paths['components'],mmap_mode='r');marginal=np.load(paths['conditional_marginal'],mmap_mode='r');conditional=np.load(paths['conditional_own'],mmap_mode='r');truth=np.array(marginal.mean(2)/100);target=np.array(components.mean(2),np.float32);prediction=read(cfg['fixed_main_prediction']);cache=np.load(prediction['result']['path']);ids=cache['indices'];assert np.array_equal(ids,np.arange(115434));K=int(cfg['K'])+1
 meta=read(NV/'resources/DATA.json');parts,_=native_parts();parts.cuda().eval().requires_grad_(False);attention=parts['attention'];heads=parts['heads'];attention.requires_grad_(True);heads.requires_grad_(True)
 with torch.no_grad():
  trajectories=torch.tensor(cache['trajectories'],device='cuda');xq=torch.cat([parts['position'](trajectories[i:i+256].flatten(2)).detach() for i in range(0,len(ids),256)]);del trajectories
 s8=W/'1028-drivor_trajectory_selection_batch8/stage2';scene=torch.tensor(np.array(np.load(s8/'cache/native_scene_v1/scene.npy',mmap_mode='r')[:,:16]),device='cuda');ego=torch.tensor(np.array(np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r')),device='cuda');scene.zero_() if cfg.get('scoring_scene_memory_zero',False) else None;yt=torch.tensor(target,device='cuda');rt=torch.tensor(truth,device='cuda',dtype=torch.float32);left,right=torch.triu_indices(K,K,1,device='cuda');train=np.array(meta['indices']['TRAIN']);pair_scale=max(1e-5,float((rt[train][:,left]-rt[train][:,right]).abs().sum(1).mean()));parameters=list(attention.parameters())+list(heads.parameters());optimizer=torch.optim.AdamW([dict(params=list(attention.parameters()),lr=1e-5,ratio=1/3),dict(params=list(heads.parameters()),lr=3e-5,ratio=1.)],weight_decay=.0001)
 extra_proof_path=cfg['engineering_extra_inputs_proof'] if a.steps else cfg['extra_inputs_proof'];extra_proof=read(extra_proof_path)
 assert extra_proof['frozen_main_A3']==read(TASKROOT/'resources/NEW_BASELINE.json')['auxiliary']
 extra_data=np.load(extra_proof['synthetic']['path']);extra_n=extra_proof['scenes'];extra_real_ids=np.load(extra_proof['real_extra_indices']['path'])
 assert len(extra_real_ids)==extra_n and set(extra_real_ids).issubset(set(train.tolist()))
 extra_valid_np=extra_data['valid'];extra_valid=torch.tensor(extra_valid_np,device='cuda')
 if cfg['extra_kind']=='REAL_EXTRA':
  extra_q=xq[extra_real_ids];extra_scene=scene[extra_real_ids];extra_ego=ego[extra_real_ids];extra_y=yt[extra_real_ids]
 else:
  assert cfg['extra_kind']=='SYN_EXTRA'
  with torch.no_grad():extra_q=parts['position'](torch.tensor(extra_data['trajectory'],device='cuda').flatten(2)).detach()
  extra_scene=torch.tensor(extra_data['scene'],device='cuda');extra_ego=torch.tensor(extra_data['ego'],device='cuda');extra_y=torch.tensor(np.nan_to_num(extra_data['components'],nan=0.),device='cuda')
 extra_slots=math.ceil(extra_n/16);slot_map={int(math.floor((i+.5)*1341/extra_slots)):i for i in range(extra_slots)}
 assert len(slot_map)==extra_slots
 terms=np.load(paths['terms'],mmap_mode='r');edges=np.load(paths['edge'],mmap_mode='r');previous=np.load(proof['previous']);policy_cache={};run.mkdir(parents=True,exist_ok=True)
 def model_hash(module):
  h=hashlib.sha256()
  for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
  return h.hexdigest()
 frozen={k:model_hash(parts[k]) for k in ['position','ego']}
 if primary:atomic(run/'INITIALIZATION.json',dict(time=stamp(),native_DrivoR=ref('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth'),IL_feedback=ref(cfg['feedback']),behavior_prediction=ref(cfg['fixed_main_prediction']),views='current front only',scoring_scene_memory_zero=cfg.get('scoring_scene_memory_zero',False),updated=['attention','heads'],frozen_hashes=frozen,components=['NC','DAC','TTC','EP','DDC','history_comfort'],score_weights=dict(NC=10,DAC=13,DDC=6,TTC=14,EP=15,comfort=2),score_weight_source='https://arxiv.org/html/2601.05083v2#S0.SS3 Table10; fixed published weights, not tuned here',comfort_label='history_comfort for v2 targets, explicit six-head adaptation rather than full nine-component scorer',ranking='conditional single-replacement incoming+outgoing EC population marginal against fixed IL Base neighbours; not independent-policy truth',evaluation='actual joint choice policy EC recomputed for full population; fixed choice S0-S4',no_new_component_heads=True,no_historical_learned_init=True,no_A3_training=True,extra_kind=cfg['extra_kind'],extra_inputs=ref(extra_proof_path),beta=.25,extra_batch=16,extra_slots_per_epoch=extra_slots,main_exposure_unchanged=85813,main_updates_unchanged=5364),True)
 def proxy(logits):
  # Same six native logits; official v2 release component aggregation weights.
  nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1);weighted=torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.);return 10.*nc+13.*dac+6.*ddc+weighted
 class Joint(torch.nn.Module):
  def __init__(self):
   super().__init__();self.attention=attention;self.heads=heads
  def forward(self,ii,ei=None):
   q,m,e=xq[ii],scene[ii],ego[ii]
   if ei is not None and ei.numel():q=torch.cat([q,extra_q[ei]]);m=torch.cat([m,extra_scene[ei]]);e=torch.cat([e,extra_ego[ei]])
   tokens=self.attention(q,m)+e;logits=torch.stack([self.heads[k](tokens).squeeze(-1) for k in KEYS],-1);return logits,proxy(logits)
 joint=Joint();ddp=DDP(joint,device_ids=[0],broadcast_buffers=False)
 def forward(ii,ei=None):return ddp(ii,ei) if torch.is_grad_enabled() else joint(ii,ei)
 def evaluate(epoch,pop):
  folder=run/f'epoch{epoch}/evaluation'/pop
  if (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
  ix=np.array(meta['indices'][pop]);scores=[];logit_chunks=[]
  with torch.inference_mode():
   for j in range(0,len(ix),128):
    logits,predicted=forward(torch.tensor(ix[j:j+128],device='cuda'));scores.append(predicted.cpu().numpy());logit_chunks.append(logits.cpu().numpy())
  scores=np.concatenate(scores);choice=scores.argmax(1)
  if pop not in policy_cache:
   lookup={int(i):j for j,i in enumerate(ix)};p=np.array([lookup.get(int(previous[i]),-1) for i in ix]);policy_cache[pop]=(np.array(terms[ix]),np.array(edges[ix]),p)
  t,edge,p=policy_cache[pop];selected=compose(t,edge,p,choice);base=compose(t,edge,p,np.zeros(len(ix),np.int64));result=npz(folder/'RESULTS.npz',indices=ix,scores=scores,component_logits=np.concatenate(logit_chunks),choice=choice,selected_per_noise=selected,Base_per_noise=base)
  d=dict(status='COMPLETE_B13_IL_CORE_EVALUATION',time=stamp(),population=pop,scenes=len(ix),ePDMS=float(selected.mean()),Base_ePDMS=float(base.mean()),delta=float((selected-base).mean()),per_noise_ePDMS=selected.mean(0).tolist(),epoch=epoch,result=result,choice_fixed_for_S0_S4=True,ordinary=True,single_front=True,exact_selected_policy_EC=True,engineering_only=bool(a.steps));atomic(folder/'COMPLETE.json',d,True);return d
 def save(epoch):
  p=run/f'epoch{epoch}/weights.pt';p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();tmp=p.with_suffix('.tmp');torch.save(dict(attention={k:v.detach().cpu() for k,v in attention.state_dict().items()},heads={k:v.detach().cpu() for k,v in heads.state_dict().items()},optimizer=optimizer.state_dict(),config=cfg),tmp);os.link(tmp,p);tmp.unlink()
 if primary:save(0);evaluate(0,'TUNE')
 dist.barrier();batch=64;steps_per_epoch=math.ceil(len(train)/batch);total=4*steps_per_epoch
 for epoch in range(1,5):
  order=train[np.random.default_rng(cfg['seed']+epoch).permutation(len(train))];order=order[:a.steps*batch] if a.steps else order;start=time.monotonic();trace=[];extra_order=np.random.default_rng(cfg['seed']+217003+epoch).permutation(extra_n);extra_exposed=0
  for step,j in enumerate(range(0,len(order),batch)):
   global_ids=order[j:j+batch];valid_count=len(global_ids);padded=np.r_[global_ids,np.repeat(global_ids[0],(-valid_count)%a.world)];local=padded[a.rank::a.world];valid=torch.tensor(np.arange(len(local))*a.world+a.rank<valid_count,device='cuda');ii=torch.tensor(local,device='cuda');optimizer.zero_grad(set_to_none=True)
   slot=step if a.steps else slot_map.get(step);global_extra=extra_order if a.steps else (extra_order[slot*16:(slot+1)*16] if slot is not None else np.array([],np.int64))
   extra_exposed+=len(global_extra);ei=None;extra_loss=yt.new_zeros(())
   if len(global_extra):
    epad=np.r_[global_extra,np.repeat(global_extra[0],(-len(global_extra))%a.world)];elocal=epad[a.rank::a.world]
    ei=torch.tensor(elocal,device='cuda',dtype=torch.long);ev=torch.tensor(np.arange(len(elocal))*a.world+a.rank<len(global_extra),device='cuda')
   all_logits,all_scores=forward(ii,ei);logits=all_logits[:len(ii)];scores=all_scores[:len(ii)]
   if len(global_extra):
    extra_raw=torch.nn.functional.binary_cross_entropy_with_logits(all_logits[len(ii):],extra_y[ei],reduction='none')
    denominator=max(1,int(extra_valid_np[global_extra].sum()));extra_loss=(extra_raw*extra_valid[ei]*ev[:,None,None]).sum()*a.world/denominator
   bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,yt[ii],reduction='none').mean((1,2));gap=rt[ii][:,left]-rt[ii][:,right];ranking=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/pair_scale;loss=((bce+ranking)*valid).sum()*a.world/valid_count+.25*extra_loss;loss.backward();gradient=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);lr=3e-5*(.1+.9*.5*(1+math.cos(math.pi*((epoch-1)*steps_per_epoch+step)/max(total,1))))
   for group in optimizer.param_groups:group['lr']=lr*group['ratio']
   optimizer.step()
   if primary and step%100==0:trace.append(dict(step=step,loss=float(loss),component=float(bce.mean()),ranking=float(ranking.mean()),gradient=float(gradient),extra_component=float(extra_loss),extra_global_batch=len(global_extra)));atomic(run/'LIVE.json',dict(time=stamp(),epoch=epoch,seconds=time.monotonic()-start,**trace[-1]))
  assert frozen=={k:model_hash(parts[k]) for k in frozen}
  digest=model_hash(joint);all_hashes=[None]*a.world;dist.all_gather_object(all_hashes,digest);assert len(set(all_hashes))==1
  if primary:
   save(epoch);atomic(run/f'epoch{epoch}/COMPLETE.json',dict(status='COMPLETE_B13_IL_SCORER_EPOCH',time=stamp(),exposed=len(order),extra_exposed=extra_exposed,trace=trace,distributed_world=a.world,all_rank_weights_equal=True),True);evaluate(epoch,'TUNE')
  dist.barrier()
 if not primary:
  dist.barrier();dist.destroy_process_group();return
 curves=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)];best=max(curves,key=lambda r:(r['ePDMS'],-r['epoch']));atomic(run/'SELECTION.json',dict(epoch=best['epoch'],TUNE_ePDMS=best['ePDMS'],uses_TEST=False),True)
 for epoch in sorted({best['epoch'],4}):
  saved=torch.load(run/f'epoch{epoch}/weights.pt',map_location='cuda',weights_only=False);attention.load_state_dict(saved['attention']);heads.load_state_dict(saved['heads']);evaluate(epoch,'TEST')
  if epoch==best['epoch']:evaluate(epoch,'TRAIN')
 atomic(run/'COMPLETE.json',dict(status='COMPLETE_B13_IL_CORE_SCORER',time=stamp(),main_epoch=best['epoch'],initialization=ref(run/'INITIALIZATION.json'),engineering_only=bool(a.steps),original_IL_G_frozen=True,no_historical_learned_init=True,no_A3_training=True,extra_kind=cfg['extra_kind'],extra_inputs=ref(extra_proof_path),main_updates=5364,extra_steps_added=0),True)
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--prediction-scope',default='formal');p.add_argument('--steps',type=int,default=0);p.add_argument('--rank',type=int,required=True);p.add_argument('--world',type=int,default=16);main(p.parse_args())
