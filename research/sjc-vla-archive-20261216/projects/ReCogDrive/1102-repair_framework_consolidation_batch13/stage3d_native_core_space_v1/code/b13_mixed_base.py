"""Final validation-selected Base and the explicitly expanded S6 training population.

No old S6 real-only selection or old post-projector inputs are implicit defaults.
Only scenes actually exposed to the selected checkpoint enter synthetic repair.
"""
from b13_common import *
import argparse,types,concurrent.futures
BASE=ROOT/'stage6_repair_after_synthetic_rl/mixed_v1'
SELECTION=ROOT/'stage5_synthetic_rl/FINAL_BASE_SELECTION_V2.json'

def selected():return read(SELECTION)['best_non_E0']

def evaluation_path(population):
 best=selected()
 if best['family']=='critical_posttrain':
  from b13_posttrain_eval import destination
  return destination(best['segment'],population)
 from b13_syn_base_eval import evaluation
 return evaluation(types.SimpleNamespace(branch='formal' if best['name']=='PURE_SYN' and best['updates']==256 else 'long/'+best['name'],segment=best['updates']//256-1))/f'formal/{population}'

def evaluate(a):
 check_code();p=evaluation_path(a.population)/'COMPLETE.json'
 if p.exists():
  d=read(p);assert not d['engineering_only'] and d['scenes']==dict(TRAIN=85813,TUNE=17475,TEST=12146)[a.population]
 else:
  best=selected()
  if best['family']=='critical_posttrain':
   from b13_posttrain_eval import pool,merge
   args=types.SimpleNamespace(segment=best['segment'],population=a.population,scope='formal');pool(args);merge(args)
  else:
   from b13_syn_base_eval import pool,merge
   args=types.SimpleNamespace(branch='formal' if best['name']=='PURE_SYN' and best['updates']==256 else 'long/'+best['name'],segment=best['updates']//256-1,population=a.population,scope='formal');pool(args);merge(args)
 atomic(BASE/f'base/{a.population}/COMPLETE.json',dict(status='READY_B13_MIXED_SELECTED_BASE_REAL_POPULATION',time=stamp(),population=a.population,evaluation=ref(p),selection=ref(SELECTION),no_new_scientific_model=True),True)

def prepare():
 environment('mixed_repair_final_base_prepare');check_code();import torch,numpy as np
 best=selected();model=read(best['model']['path']);native=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json');initial=torch.load(native['weights']['path'],map_location='cpu',weights_only=False);saved=torch.load(model['actor']['path'],map_location='cpu',weights_only=False);state=saved['head'];assert set(state)==set(initial['state']);changed=[]
 for key in state:
  if key.startswith(('eta.','ddim_','ddpm_')):assert torch.equal(state[key],initial['state'][key]),key
  if key.startswith('feature_encoder.') and not torch.equal(state[key],initial['state'][key]):changed.append(key)
 if best['family']=='critical_posttrain':assert changed
 else:assert not changed
 target=BASE/'base/NATIVE_HEAD.pt';target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();tmp=target.with_suffix('.tmp');torch.save(dict(config=initial['config'],state=state,identity=model),tmp);os.link(tmp,target);tmp.unlink()
 meta=read(NV/'resources/DATA.json');populations={i:pop for pop in ['TRAIN','TUNE','TEST'] for i in meta['indices'][pop]};rows=[dict(r,domain='REAL_REPLAY',identity='REAL|'+r['token'],population=populations[r['global_index']]) for r in meta['rows']]
 assert [r['global_index'] for r in rows]==list(range(115434));sources=read(ROOT/'stage5_synthetic_rl/native_recipe/DATA.json');all_syn={r['sample_id']:r for r in sources['rows'] if r['domain']=='SYNTHETIC'};seen=read(BASE/'TRAINING_SYNTHETIC_SOURCES.json');real_train={meta['rows'][i]['token']:meta['rows'][i] for i in meta['indices']['TRAIN']}
 for item in sorted(seen['rows'],key=lambda r:r['sample_id']):
  assert item['actual_exposures']>0 and item['source_token'] in real_train;row=dict(all_syn[item['sample_id']],global_index=len(rows),population='SYN_TRAIN',actual_exposures=item['actual_exposures']);assert row['session']==real_train[row['source_token']]['session'];rows.append(row)
 assert len({r['identity'] for r in rows})==len(rows);indices={k:list(v) for k,v in meta['indices'].items()};indices['SYN_TRAIN']=list(range(115434,len(rows)));indices['TRAIN_ALL']=indices['TRAIN']+indices['SYN_TRAIN'];oldteacher=read(W/'1101-repair_selection_integration_batch11/stage4/teacher32/COMPLETE.json');teacher_real=np.load(oldteacher['result']['path'])['indices'].tolist();assert set(teacher_real)<=set(indices['TRAIN']);teacher=teacher_real+indices['SYN_TRAIN']
 atomic(BASE/'DATA.json',dict(status='READY_B13_REAL_PLUS_EXPOSED_SYNTHETIC_REPAIR_DATA',time=stamp(),rows=rows,indices=indices,teacher_indices=teacher,teacher_real=32768,teacher_synthetic=len(seen['rows']),training_weights='equal scene weights within expanded stage-specific populations; FH/fit full realTRAIN+all exposed SYN, A fixed real32768+all exposed SYN',same_source_session_fold_across_domains=True,source=ref(BASE/'TRAINING_SYNTHETIC_SOURCES.json'),real_evaluation_unchanged=True,synthetic_score='observed4s_5_5_2_TTC_valid_about3.1s_not_official_real_PDMS'),True)
 atomic(BASE/'base/COMPLETE.json',dict(status='READY_B13_FINAL_EXPANDED_REPAIR_BASE',time=stamp(),selection=ref(SELECTION),weights=ref(target),model=best['model'],own_checkpoint_projector_changed=bool(changed),changed_projector_keys=changed,can_reuse_original_post384=not bool(changed),frozen_VLM_pre1536_reusable=True,expanded_data=ref(BASE/'DATA.json'),full_real_evaluation_mandatory=True),True);print('FINAL_MIXED_BASE_PREPARED',best['name'],len(rows),len(teacher),flush=True)

def head():
 import torch
 from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
 saved=torch.load(read(BASE/'base/COMPLETE.json')['weights']['path'],map_location='cpu',weights_only=False);model=ReCogDriveDiffusionPlanner(saved['config']);model.load_state_dict(saved['state'],strict=True);return model.cuda().float().eval().requires_grad_(False)

def cache_worker(a):
 environment(f'mixed_own_projector/{a.scope}/{a.rank}');check_code();import numpy as np,torch
 from b13_native_inputs import Inputs
 from b13_il_library import Inputs as OldInputs
 from b10_driver_teacher import sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;meta=read(BASE/'DATA.json');base=read(BASE/'base/COMPLETE.json');rows=meta['rows']
 if a.scope in ['DSW','real16']:
  count=1 if a.scope=='DSW' else 32;rows=[r for r in rows if r['domain']=='REAL_REPLAY'][:count]+[r for r in rows if r['domain']=='SYNTHETIC'][:count]
 elif not base['own_checkpoint_projector_changed']:rows=[r for r in rows if r['domain']=='SYNTHETIC']
 rows=rows[a.rank::a.world];reader=Inputs();old=OldInputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');model=head();folder=BASE/f'input_cache/{a.scope}/workers/{a.rank:03d}';begin=time.monotonic();receipts=[]
 for chunk,first in enumerate(range(0,len(rows),64)):
  subset=rows[first:first+64];dest=folder/f'chunk{chunk:04d}'
  if (dest/'COMPLETE.json').exists():receipts.append(read(dest/'COMPLETE.json'));continue
  if dest.exists():dest.rename(dest.with_name(dest.name+'.incomplete_preserved_'+str(time.time_ns())))
  dest.mkdir(parents=True,exist_ok=True);z=np.lib.format.open_memmap(dest/'z.npy',mode='w+',dtype=np.float32,shape=(len(subset),2800,384));mask=np.zeros((len(subset),2800),bool);aux=np.zeros((len(subset),24),np.float32);means=np.zeros((len(subset),384),np.float32);checks=[]
  with concurrent.futures.ThreadPoolExecutor(1) as prefetch:
   future=prefetch.submit(reader.one,subset[0])
   for j,row in enumerate(subset):
    value=future.result()
    if j+1<len(subset):future=prefetch.submit(reader.one,subset[j+1])
    assert value['hidden'].shape==(2800,1536) and value['mask'].shape==(2800,)
    with torch.inference_mode():actual=model.feature_encoder(torch.tensor(value['hidden'][None],device='cuda'))[0].cpu().numpy()
    z[j]=actual;mask[j]=value['mask'];aux[j]=value['aux'];means[j]=actual[mask[j]].mean(0)
    if not base['own_checkpoint_projector_changed'] and row['domain']=='REAL_REPLAY':
     prior=old.one(row['global_index']);error=float(np.max(abs(actual-prior['z'])));assert error<1e-6;assert np.array_equal(mask[j],prior['mask']) and np.array_equal(aux[j],prior['aux'])
    if a.scope=='DSW':
     from transformers.feature_extraction_utils import BatchFeature
     token=row['token'] if row['domain']=='REAL_REPLAY' else read(__import__('b13_native_inputs').synthetic_folder(row)/'COMPLETE.json')['identity']['token'];h=torch.tensor(value['hidden'][None],device='cuda');av=torch.tensor(aux[j:j+1],device='cuda');torch.manual_seed(seed(token));torch.cuda.manual_seed_all(seed(token))
     with torch.no_grad():direct=model.get_action(h,BatchFeature(data=dict(his_traj=av[:,:12],status_feature=av[:,12:20])),deterministic=False)['pred_traj'].reshape(8,3);suffix=sample_chain(model,torch.tensor(actual[None],device='cuda'),av,token,noise=0)[1]
     parity=float((direct-suffix).abs().max());assert parity<2e-4;checks.append(dict(identity=row['identity'],native_vs_projected_suffix_error=parity))
  z.flush()
  for name,value in [('mask',mask),('aux',aux),('means',means)]:
   with (dest/(name+'.npy')).open('xb') as stream:np.save(stream,value)
  small=npz(dest/'SMALL.npz',indices=np.array([r['global_index'] for r in subset]),mask=mask,aux=aux,means=means);receipt=dict(status='COMPLETE_B13_MIXED_OWN_PROJECTOR_CHUNK',time=stamp(),indices=[r['global_index'] for r in subset],z_path=str(dest/'z.npy'),small=small,base=ref(BASE/'base/COMPLETE.json'),checks=checks);atomic(dest/'COMPLETE.json',receipt,True);receipts.append(receipt);atomic(folder/'LIVE.json',dict(time=stamp(),done=first+len(subset),total=len(rows),seconds=time.monotonic()-begin))
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_OWN_PROJECTOR_RANK',time=stamp(),rank=a.rank,scenes=len(rows),chunks=[str(folder/f'chunk{i:04d}/COMPLETE.json') for i in range(len(receipts))]),True)

def engineering_gate():
 global BASE
 environment('mixed_base_engineering_DSW');check_code();import torch,numpy as np
 BASE=ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/engineering/projector_DSW_v1';initial=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json');original=torch.load(initial['weights']['path'],map_location='cpu',weights_only=False);gate=read(ROOT/'stage5_synthetic_rl/posttrain_critical_v1/engineering/REAL16_GATE.json');trained=read(ROOT/f'stage5_synthetic_rl/posttrain_critical_v1/runs/{gate["run_scope"]}/segment000/COMPLETE.json');saved=torch.load(trained['weights']['path'],map_location='cpu',weights_only=False);target=BASE/'base/NATIVE_HEAD.pt';target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();torch.save(dict(config=original['config'],state=saved['head']),target)
 source=read(ROOT/'stage5_synthetic_rl/posttrain_critical_v1/DATA.json');rows=[next(r for r in source['rows'] if r['domain']=='REAL_REPLAY'),dict(next(r for r in source['rows'] if r['domain']=='SYNTHETIC'),global_index=115434)];atomic(BASE/'DATA.json',dict(rows=rows,engineering_only=True),True);atomic(BASE/'base/COMPLETE.json',dict(weights=ref(target),own_checkpoint_projector_changed=True,engineering_only=True),True);cache_worker(types.SimpleNamespace(scope='DSW',rank=0,world=1));d=read(BASE/'input_cache/DSW/workers/000/chunk0000/COMPLETE.json');assert len(d['checks'])==2 and all(r['native_vs_projected_suffix_error']<2e-4 for r in d['checks']);atomic(BASE.parent.parent/'ENGINEERING_DSW_GATE.json',dict(status='PASS_B13_MIXED_REAL_SYN_OWN_PROJECTOR_DSW',time=stamp(),changed_projector_checkpoint=ref(ROOT/f'stage5_synthetic_rl/posttrain_critical_v1/runs/{gate["run_scope"]}/segment000/COMPLETE.json'),cases=d['checks'],not_final_Base=True,no_old_GT_optimization_recomputed=True),True);print('MIXED_REAL_SYN_PROJECTOR_DSW_PASS',flush=True)

def cache_pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/f'input_cache/{a.scope}/pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j,device in enumerate(devices):
  rank=a.pool*16+j;log=(folder/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'cache_worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 errors=[]
 for child,log,rank in children:
  code=child.wait();log.close()
  if code:errors.append(dict(rank=rank,returncode=code))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_OWN_PROJECTOR_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)

def cache_gate(a):
 check_code();import numpy as np
 expected=[r for r in read(BASE/'DATA.json')['rows'] if r['domain']=='REAL_REPLAY'][:(1 if a.scope=='DSW' else 32)]+[r for r in read(BASE/'DATA.json')['rows'] if r['domain']=='SYNTHETIC'][:(1 if a.scope=='DSW' else 32)];actual=[];errors=[]
 for rank in range(1 if a.scope=='DSW' else 16):
  receipt=read(BASE/f'input_cache/{a.scope}/workers/{rank:03d}/COMPLETE.json')
  for path in receipt['chunks']:
   d=read(path);z=np.load(d['z_path'],mmap_mode='r');small=np.load(d['small']['path']);assert z.shape==(len(d['indices']),2800,384) and np.isfinite(z).all();actual+=d['indices'];errors.extend(d['checks']);assert np.array_equal(np.load(Path(d['z_path']).parent/'mask.npy'),small['mask']) and np.array_equal(np.load(Path(d['z_path']).parent/'aux.npy'),small['aux'])
 assert sorted(actual)==sorted(r['global_index'] for r in expected)
 if a.scope=='DSW':assert len(errors)==2 and max(r['native_vs_projected_suffix_error'] for r in errors)<2e-4
 atomic(BASE/f'input_cache/{a.scope}_GATE.json',dict(status='PASS_B13_MIXED_OWN_PROJECTOR_DSW' if a.scope=='DSW' else 'PASS_B13_MIXED_OWN_PROJECTOR_REAL16',time=stamp(),scenes=len(actual),source=ref(BASE/'base/COMPLETE.json'),indices=actual,checks=errors),True)

def cache_merge():
 check_code();import numpy as np
 meta=read(BASE/'DATA.json');source=read(BASE/'base/COMPLETE.json');size=len(meta['rows']);mapping=np.full((size,2),-1,np.int64);shards=[]
 if not source['own_checkpoint_projector_changed']:
  old=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');mapping[:115434]=np.load(old['mapping']);shards+=old['shards']
 for rank in range(64):
  r=read(BASE/f'input_cache/formal/workers/{rank:03d}/COMPLETE.json')
  for path in r['chunks']:
   d=read(path);assert d['base']==ref(BASE/'base/COMPLETE.json');indices=np.array(d['indices']);assert np.all(mapping[indices]==-1);mapping[indices]=np.stack([np.full(len(indices),len(shards)),np.arange(len(indices))],1);shards.append(str(Path(d['z_path']).parent))
 assert (mapping>=0).all();path=BASE/'input_cache/MAPPING.npy'
 with path.open('xb') as stream:np.save(stream,mapping)
 atomic(BASE/'input_cache/COMPLETE.json',dict(status='COMPLETE_B13_MIXED_OWN_PROJECTOR_INPUTS',time=stamp(),scenes=size,mapping=str(path),mapping_sha256=sha(path),shards=shards,precision='float32 post; original input padding and masks preserved',base=ref(BASE/'base/COMPLETE.json'),old_real_post_reused_only_when_projection_bit_identical=not source['own_checkpoint_projector_changed'],source_pre1536_unchanged=True),True)

def dispatch():
 check_code();code=Path(__file__).resolve();tasks=[];prefix='b13_r063_final_expanded_Base';prereq=[need(SELECTION,'FROZEN_B13_EXPANDED_REPAIR_FINAL_BASE_BY_TUNE'),need(BASE/'TRAINING_SYNTHETIC_SOURCES.json','FROZEN_B13_REPAIR_ACTUALLY_TRAINED_SYNTHETIC_SOURCES')]
 tasks.append(submit(prefix+'_prepare',code,['prepare'],cpu=24,needs=prereq,priority=9))
 for pop in ['TEST','TRAIN','TUNE']:tasks.append(submit(prefix+'_'+pop,code,['evaluate','--population',pop],gpu=16,cpu=112,needs=[need(BASE/'base/COMPLETE.json','READY_B13_FINAL_EXPANDED_REPAIR_BASE')],priority=15))
 tasks.append(submit(prefix+'_projector_DSW',code,['cache_worker','--scope','DSW','--world',1],gpu=1,cpu=8,needs=[need(BASE/'base/COMPLETE.json','READY_B13_FINAL_EXPANDED_REPAIR_BASE')],priority=17))
 atomic(ROOT/'resources/submissions/r063_mixed_base.json',dict(time=stamp(),tasks=tasks,source=ref(code),scope='final Base full real evaluation plus explicit expanded dataset and own-projector smoke; subsequent cache formal gated separately'),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate','cache_worker','cache_pool','cache_gate','cache_merge','dispatch','engineering_gate']);p.add_argument('--population',choices=['TRAIN','TUNE','TEST'],default='TEST');p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'evaluate':lambda:evaluate(a),'cache_worker':lambda:cache_worker(a),'cache_pool':lambda:cache_pool(a),'cache_gate':lambda:cache_gate(a),'cache_merge':cache_merge,'dispatch':dispatch,'engineering_gate':engineering_gate}[a.action]()
