"""Clean front-only F/H adaptation: official initialization, real six components and real gaps."""
from b13_common import *
import argparse,math
def main(a):
 cfg=read(a.config);environment('v1_score/'+cfg['name']+'/'+a.scope,kind='drivor');check_code()
 import torch,numpy as np
 from b8s2_model_v1 import native_parts,KEYS,proxy
 torch.set_num_threads(1);torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 workflow=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'));s8=W/'1028-drivor_trajectory_selection_batch8/stage2';b8=s8.parent;meta=read(cfg.get('data_manifest',str(s8/'manifests/DATA.json')));prediction=read(workflow/'predictions'/cfg['name']/a.prediction_scope/'COMPLETE.json');cache=np.load(prediction['result']['path']);ids=cache['indices'];population_size=len(meta['rows']) if 'rows' in meta else len(meta['tokens']);lookup=np.full(population_size,-1,np.int64);lookup[ids]=np.arange(len(ids));raw=np.load(cfg.get('components_path',str(b8/'analysis/true_feedback/D_C8_original/COMPONENTS.npy')),mmap_mode='r');truth=np.array(raw[ids,...,0].mean(2)*100);target=np.array(raw[ids].mean(2)[...,[1,2,3,4,6,5]])
 source_checkpoint=Path('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth');parts,_=native_parts();parts.cuda().eval().requires_grad_(False);attention=parts['attention'];heads=parts['heads'];attention.requires_grad_(True);heads.requires_grad_(True)
 with torch.no_grad():
  trajectories=torch.tensor(cache['trajectories'],device='cuda');xq=torch.cat([parts['position'](trajectories[i:i+256].flatten(2)).detach() for i in range(0,len(ids),256)]);del trajectories
 scene=torch.tensor(np.array(np.load(cfg.get('scene_path',str(s8/'cache/native_scene_v1/scene.npy')),mmap_mode='r')[ids,:16]),device='cuda');ego=torch.tensor(np.array(np.load(cfg.get('ego_path',str(s8/'cache/native_scene_v1/ego.npy')),mmap_mode='r')[ids]),device='cuda');yt=torch.tensor(target,device='cuda');rt=torch.tensor(truth/100,device='cuda',dtype=torch.float32);candidates=int(cfg.get('K',8))+1;tri=torch.triu_indices(candidates,candidates,1,device='cuda');left,right=tri
 train=np.array(meta['indices'][cfg.get('score_training_population','TRAIN')]);train=train[lookup[train]>=0];pair_scale=max(1e-5,float((rt[lookup[train]][:,left]-rt[lookup[train]][:,right]).abs().sum(1).mean()));parameters=list(attention.parameters())+list(heads.parameters());optimizer=torch.optim.AdamW([dict(params=list(attention.parameters()),lr=1e-5,ratio=1/3),dict(params=list(heads.parameters()),lr=3e-5,ratio=1.)],weight_decay=.0001)
 run=workflow/'scorers'/cfg['name']/a.scope;run.mkdir(parents=True,exist_ok=True)
 if (run/'COMPLETE.json').exists():return
 def state_hash(module):
  h=hashlib.sha256()
  for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
  return h.hexdigest()
 frozen_before={k:state_hash(parts[k]) for k in ['position','ego']}
 atomic(run/'INITIALIZATION.json',dict(time=stamp(),source=ref(source_checkpoint),behavior_prediction=ref(workflow/'predictions'/cfg['name']/a.prediction_scope/'COMPLETE.json'),no_historical_learned_init=True,views='no independent scoring visual memory; A3 still uses front-derived VLM condition',scoring_scene_memory_zero=True,updated=['attention','heads'],frozen_hashes=frozen_before,update_parameters=sum(p.numel() for p in parameters),training_teacher='actual current-Base G candidate five-noise mean six components and PDMS gaps',base_family=cfg.get('base_family','RL_ORIGINAL'),native_head_source=cfg.get('native_head_source'),soft_score_teacher=None),True)
 # Constant zero memory preserves candidate/self-attention capacity and ego.
 scene.zero_();assert not torch.count_nonzero(scene)
 def forward(ii):
  tokens=attention(xq[ii],scene[ii])+ego[ii];logits=torch.stack([heads[k](tokens).squeeze(-1) for k in KEYS],-1);return logits,proxy(logits)
 def save(epoch):
  path=run/f'epoch{epoch}/weights.pt';path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists();tmp=path.with_suffix('.tmp');torch.save(dict(attention={k:v.detach().cpu() for k,v in attention.state_dict().items()},heads={k:v.detach().cpu() for k,v in heads.state_dict().items()},optimizer=optimizer.state_dict(),config=cfg),tmp);os.link(tmp,path);tmp.unlink()
 def evaluate(epoch,pop):
  folder=run/f'epoch{epoch}/evaluation'/pop
  if (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
  ix=np.array(meta['indices'][pop]);ix=ix[lookup[ix]>=0];values=[]
  with torch.inference_mode():
   for st in range(0,len(ix),128):values.append(forward(torch.tensor(lookup[ix[st:st+128]],device='cuda'))[1].cpu().numpy())
  scores=np.concatenate(values);choice=scores.argmax(1);selected=truth[lookup[ix],choice];base=truth[lookup[ix],0];per_noise=np.array(raw[ix,choice,:,0])*100;result=npz(folder/'RESULTS.npz',indices=ix,scores=scores,choice=choice,selected_PDMS=selected,base_PDMS=base,selected_per_noise=per_noise)
  d=dict(status='COMPLETE_B13_V1_CORE_EVALUATION',time=stamp(),population=pop,scenes=len(ix),PDMS=float(selected.mean()),Base_PDMS=float(base.mean()),delta=float((selected-base).mean()),per_noise_PDMS=per_noise.mean(0).tolist(),epoch=epoch,result=result,choice_fixed_for_S0_S4=True,selection_input='single fixed S0 auxiliary prediction and ego; independent scoring scene memory zero',ordinary=True,engineering_only=a.small,metric='synthetic_observed4s_proxy5_5_2' if pop=='SYN_TRAIN' else 'official_real_PDMS')
  atomic(folder/'COMPLETE.json',d,True);return d
 save(0);evaluate(0,'TUNE');batch=64;epochs=4;steps_per_epoch=math.ceil(len(train)/batch);total=epochs*steps_per_epoch
 for epoch in range(1,epochs+1):
  order=train[np.random.default_rng(cfg['seed']+epoch).permutation(len(train))];order=order[:a.steps*batch] if a.steps else order;begin=time.monotonic();trace=[]
  for step,st in enumerate(range(0,len(order),batch)):
   ii=torch.tensor(lookup[order[st:st+batch]],device='cuda');optimizer.zero_grad(set_to_none=True);logits,scores=forward(ii);bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,yt[ii],reduction='none').mean((1,2));gap=rt[ii][:,left]-rt[ii][:,right];ranking=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/pair_scale;loss=(bce+ranking).mean();loss.backward();gradient=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);lr=3e-5*(.1+.9*.5*(1+math.cos(math.pi*((epoch-1)*steps_per_epoch+step)/max(total,1))))
   for group in optimizer.param_groups:group['lr']=lr*group['ratio']
   optimizer.step()
   if step%100==0:trace.append(dict(step=step,loss=float(loss),component=float(bce.mean()),ranking=float(ranking.mean()),gradient=float(gradient)));atomic(run/'LIVE.json',dict(time=stamp(),epoch=epoch,seconds=time.monotonic()-begin,**trace[-1]))
  assert frozen_before=={k:state_hash(parts[k]) for k in frozen_before};save(epoch);atomic(run/f'epoch{epoch}/COMPLETE.json',dict(status='COMPLETE_B13_V1_SCORER_EPOCH',time=stamp(),exposed=len(order),trace=trace),True);evaluate(epoch,'TUNE')
 curves=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(epochs+1)];best=max(curves,key=lambda r:(r['PDMS'],-r['epoch']));atomic(run/'SELECTION.json',dict(epoch=best['epoch'],TUNE_PDMS=best['PDMS'],uses_TEST=False),True)
 for e in sorted({best['epoch'],epochs}):
  saved=torch.load(run/f'epoch{e}/weights.pt',map_location='cuda',weights_only=False);attention.load_state_dict(saved['attention']);heads.load_state_dict(saved['heads']);evaluate(e,'TEST')
  if e==best['epoch']:
   evaluate(e,'TRAIN')
   if 'SYN_TRAIN' in meta['indices']:evaluate(e,'SYN_TRAIN')
 atomic(run/'COMPLETE.json',dict(status='COMPLETE_B13_V1_CORE_SCORER',time=stamp(),main_epoch=best['epoch'],initialization=ref(run/'INITIALIZATION.json'),engineering_only=a.small,original_G_frozen=True,no_historical_learned_init=True),True);print('B13_CORE_SCORER_COMPLETE',cfg['name'],best['epoch'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--prediction-scope',default='formal');p.add_argument('--small',action='store_true');p.add_argument('--steps',type=int,default=0);main(p.parse_args())
