"""Real official evaluation of each native course checkpoint with its own projector."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,types
from b13_posttrain_train import root as training_root
BASE=ROOT/'stage5_synthetic_rl/posttrain_critical_v1'

def destination(segment,pop,scope='formal'):return BASE/f'evaluation/segment{segment:03d}/{scope}/{pop}'

def publication(a):
 check_code();done=read(training_root('formal',a.segment)/'COMPLETE.json');assert not done['engineering_only'];cfg=read(B1/'configs/repair_final_baseline.json');cfg.pop('checkpoint',None);cfg.pop('checkpoint_sha256',None)
 atomic(BASE/f'evaluation/segment{a.segment:03d}/MODEL.json',dict(status='PUBLISHED_B13_POSTTRAIN_PROJECTOR_RL_CHECKPOINT',time=stamp(),actor=done['weights'],config=cfg,original_base=ref(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json'),completed_updates=done['completed_updates'],epoch=done['specification']['epoch']+1,source=ref(training_root('formal',a.segment)/'COMPLETE.json'),projector_trainable_and_must_not_use_old_post_cache=True),True)

def make_head(segment):
 import torch
 from b13_native_core import native_head
 from b13_syn_rl_core import projected_forward
 head=native_head();model=read(BASE/f'evaluation/segment{segment:03d}/MODEL.json');saved=torch.load(model['actor']['path'],map_location='cuda',weights_only=False);head.load_state_dict(saved['head'],strict=True);head=head.eval().requires_grad_(False);head.feature_encoder.forward=types.MethodType(projected_forward,head.feature_encoder);return head,model

def worker(a):
 environment(f'posttrain_RL_evaluation/{a.segment}/{a.population}/{a.scope}/{a.rank}');check_code();import torch,numpy as np
 from b13_native_inputs import Inputs
 from b10_driver_teacher import sample_chain
 from b13_strength_collect import score,score_init,FIELDS
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;head,model=make_head(a.segment);meta=read(NV/'resources/DATA.json');ids=meta['indices'][a.population];ids=ids[:64] if a.scope=='real16' else ids;ids=ids[a.rank::a.world];reader=Inputs();folder=destination(a.segment,a.population,a.scope)/f'workers/{a.rank:03d}';start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring,concurrent.futures.ThreadPoolExecutor(1) as prefetch:
  def load(i):return reader.one(dict(meta['rows'][i],domain='REAL_REPLAY'))
  for chunk,first in enumerate(range(0,len(ids),32)):
   out=folder/f'chunks/{chunk:03d}';subset=ids[first:first+32]
   if (out/'COMPLETE.json').exists():
    old=read(out/'COMPLETE.json');assert old['model']==model['actor'];continue
   plans=np.zeros((len(subset),5,8,3),np.float32);values=np.zeros((len(subset),5,7),np.float64);pending=[];future=prefetch.submit(load,subset[0])
   for j,i in enumerate(subset):
    input_=future.result()
    if j+1<len(subset):future=prefetch.submit(load,subset[j+1])
    row=meta['rows'][i];h=torch.tensor(input_['hidden'],device='cuda')[None];aux=torch.tensor(input_['aux'],device='cuda')[None]
    with torch.no_grad():z=head.feature_encoder(h);plans[j]=np.stack([sample_chain(head,z,aux,row['token'],noise=n)[1].cpu().numpy() for n in range(5)])
    metric=row['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
    if metric.startswith(old):metric=str(W/metric[len(old):])
    pending.append((j,scoring.submit(score,dict(token=row['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=model['config']['scoring'],records=[dict(arm='native_continued_Base',seed_index=n,trajectory=plans[j,n].tolist()) for n in range(5)]))))
    if len(pending)>=2:
     index,scored=pending.pop(0);result=scored.result(timeout=1800);values[index]=[[r['score'][f] for f in FIELDS] for r in result]
   for index,scored in pending:values[index]=[[r['score'][f] for f in FIELDS] for r in scored.result(timeout=1800)]
   assert np.isfinite(plans).all() and np.isfinite(values).all();artifact=npz(out/'OUTPUTS.npz',indices=np.array(subset),trajectories=plans,components=values);atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_POSTTRAIN_RL_REAL_EVAL_CHUNK',time=stamp(),scenes=len(subset),model=model['actor'],result=artifact),True);atomic(folder/'LIVE.json',dict(time=stamp(),done=first+len(subset),total=len(ids),seconds=time.monotonic()-start))
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_POSTTRAIN_RL_REAL_EVAL_RANK',time=stamp(),rank=a.rank,scenes=len(ids),chunk_count=(len(ids)+31)//32,model=model['actor']),True)

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=destination(a.segment,a.population,a.scope)/'launches';folder.mkdir(parents=True,exist_ok=True);children=[]
 for rank in range(64):
  log=(folder/f'rank{rank:03d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--segment',str(a.segment),'--population',a.population,'--scope',a.scope,'--rank',str(rank),'--world','64'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,rank))
 errors=[]
 for p,log,rank in children:
  result=p.wait();log.close()
  if result:errors.append(dict(rank=rank,returncode=result))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_POSTTRAIN_RL_REAL_EVAL_POOL',time=stamp(),scope=a.scope,population=a.population,segment=a.segment),True)

def merge(a):
 check_code();import numpy as np
 folder=destination(a.segment,a.population,a.scope);packs=[]
 for rank in range(64):
  d=read(folder/f'workers/{rank:03d}/COMPLETE.json')
  for chunk in range(d['chunk_count']):
   receipt=read(folder/f'workers/{rank:03d}/chunks/{chunk:03d}/COMPLETE.json');packs.append(np.load(receipt['result']['path']))
 ids=np.concatenate([p['indices'] for p in packs]);order=np.argsort(ids);ids=ids[order];expected=np.array(read(NV/'resources/DATA.json')['indices'][a.population]);expected=expected[:64] if a.scope=='real16' else expected;assert np.array_equal(ids,np.sort(expected));plans=np.concatenate([p['trajectories'] for p in packs])[order];values=np.concatenate([p['components'] for p in packs])[order];reference=np.load(W/'1028-drivor_trajectory_selection_batch8/analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');old=np.array(reference[ids,0,:,0])*100;current=values[...,0]*100;artifact=npz(folder/'RESULTS.npz',indices=ids,trajectories=plans,components=values,Base_PDMS=old,selected_PDMS=current)
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_POSTTRAIN_RL_TRUE_REAL_EVALUATION',time=stamp(),engineering_only=a.scope!='formal',population=a.population,scenes=len(ids),PDMS=float(current.mean()),Base_PDMS=float(old.mean()),delta=float((current-old).mean()),per_noise_PDMS=current.mean(0).tolist(),result=artifact,model=ref(BASE/f'evaluation/segment{a.segment:03d}/MODEL.json'),own_checkpoint_projector_used=True,old_post384_not_used=True),True);print('POSTTRAIN_RL_FULL_REAL_EVALUATION',a.segment,a.population,float(current.mean()),flush=True)

def gate():
 environment('native_changed_projector_evaluation_gate');check_code();import torch,numpy as np
 from b13_native_core import native_head
 from b13_native_inputs import Inputs
 from b13_syn_rl_core import projected_forward
 from b10_driver_teacher import sample_chain
 from transformers.feature_extraction_utils import BatchFeature
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;head=native_head().eval().requires_grad_(False);source=read(training_root(read(BASE/'engineering/REAL16_GATE.json').get('run_scope','real16'),0)/'COMPLETE.json');head.load_state_dict(torch.load(source['weights']['path'],map_location='cuda',weights_only=False)['head'],strict=True);reader=Inputs();data=read(BASE/'DATA.json')['rows'];cases=[data[0],next(r for r in data if r['domain']=='SYNTHETIC')];checks=[]
 for row in cases:
  value=reader.one(row);h=torch.tensor(value['hidden'],device='cuda')[None];aux=torch.tensor(value['aux'],device='cuda')[None]
  if row['domain']=='SYNTHETIC':
   from b13_native_inputs import synthetic_folder
   token=read(synthetic_folder(row)/'COMPLETE.json')['identity']['token']
  else:token=row['token']
  head.feature_encoder.forward=types.MethodType(torch.nn.Linear.forward,head.feature_encoder)
  with torch.no_grad():
   torch.manual_seed(seed(token));torch.cuda.manual_seed_all(seed(token));original=head.get_action(h,BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20])),deterministic=False)['pred_traj'].reshape(8,3);head.feature_encoder.forward=types.MethodType(projected_forward,head.feature_encoder);z=head.feature_encoder(h);_,optimized=sample_chain(head,z,aux,token,noise=0)
  error=float((original-optimized).abs().max());assert error<2e-4;checks.append(dict(domain=row['domain'],identity=row['identity'],maximum_original_get_action_error=error))
 atomic(BASE/'engineering/EVALUATION_DSW_GATE.json',dict(status='PASS_B13_POSTTRAIN_UPDATED_PROJECTOR_EVALUATION_DSW',time=stamp(),checks=checks,actual_changed_projector_from_real16=True,original_get_action_replayed=True,pre1536_required=True,not_formal_performance=True),True);print('POSTTRAIN_UPDATED_PROJECTOR_EVALUATION_GATE_PASS',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['publication','worker','pool','merge','gate']);p.add_argument('--segment',type=int,default=0);p.add_argument('--population',choices=['TRAIN','TUNE','TEST'],default='TUNE');p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args();{'publication':lambda:publication(a),'worker':lambda:worker(a),'pool':lambda:pool(a),'merge':lambda:merge(a),'gate':gate}[a.action]()
