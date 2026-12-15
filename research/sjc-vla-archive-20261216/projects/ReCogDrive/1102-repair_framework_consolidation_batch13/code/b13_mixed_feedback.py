"""New-Base feedback: real official PDMS, synthetic explicitly observed-horizon proxy."""
from b13_common import *
from b13_mixed_base import BASE,head,evaluation_path
import argparse,concurrent.futures,multiprocessing
FIELDS=['score','no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','comfort','driving_direction_compliance']

def score_init():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('mixed_repair_scoring/'+str(os.getpid()))

def score(job):
 if job['row']['domain']=='REAL_REPLAY':
  from b13_strength_collect import score as real_score
  return real_score(job)
 from b13_syn_critical_screen import score as synthetic_score
 values=synthetic_score(dict(row=job['row'],plans=[r['trajectory'] for r in job['records']]));return [dict(record,score={key:float(value) for key,value in zip(FIELDS,row)},scoring_protocol='observed4s_5_5_2_TTC_valid_about3.1s') for record,row in zip(job['records'],values)]

def synthetic_worker(a):
 environment(f'mixed_Base_SYN/{a.scope}/{a.rank}');check_code();import numpy as np,torch
 from b13_il_library import Inputs
 from b10_driver_teacher import sample_chain,random_stream
 from b13_native_inputs import synthetic_folder
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;meta=read(BASE/'DATA.json');rows=[r for r in meta['rows'] if r['domain']=='SYNTHETIC'];rows=rows[:1] if a.scope=='DSW' else rows[:64] if a.scope=='real16' else rows;rows=rows[a.rank::a.world];model=head();reader=Inputs(BASE/'input_cache/COMPLETE.json');out=BASE/f'base/synthetic/{a.scope}/workers/{a.rank:03d}';begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring:
  for chunk,first in enumerate(range(0,len(rows),32)):
   batch=rows[first:first+32];dest=out/f'chunks/{chunk:04d}'
   if (dest/'COMPLETE.json').exists():continue
   plans=[];pending=[];probes=[]
   for row in batch:
    data=reader.one(row['global_index']);z=torch.tensor(data['z'],device='cuda')[None];aux=torch.tensor(data['aux'],device='cuda')[None];token=read(synthetic_folder(row)/'COMPLETE.json')['identity']['token']
    with torch.no_grad():value=np.stack([sample_chain(model,z,aux,token,noise=n)[1].cpu().numpy() for n in range(5)])
    initial,increments=random_stream(token);probes.append(torch.cat([initial,*increments],0).cpu().numpy());plans.append(value);pending.append(scoring.submit(score,dict(row=row,records=[dict(arm='continued_Base',seed_index=n,trajectory=value[n].tolist()) for n in range(5)])))
   feedback=[p.result(timeout=1800) for p in pending];values=np.array([[[r['score'][f] for f in FIELDS] for r in results] for results in feedback],np.float64);assert values.shape==(len(batch),5,7) and np.isfinite(values).all();artifact=npz(dest/'OUTPUTS.npz',indices=np.array([r['global_index'] for r in batch]),trajectories=np.array(plans,np.float32),components=values,probe=np.array(probes,np.float32));atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_NEW_BASE_SYN_FEEDBACK_CHUNK',time=stamp(),scenes=len(batch),result=artifact,base=ref(BASE/'base/COMPLETE.json'),metric='observed4s5_5_2_not_official_real_PDMS'),True);atomic(out/'LIVE.json',dict(time=stamp(),done=first+len(batch),total=len(rows),seconds=time.monotonic()-begin))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_NEW_BASE_SYN_FEEDBACK_RANK',time=stamp(),scenes=len(rows),chunk_count=(len(rows)+31)//32),True)

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/f'base/synthetic/{a.scope}/launches';folder.mkdir(parents=True,exist_ok=True);children=[]
 for rank in range(64):
  log=(folder/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'synthetic_worker','--scope',a.scope,'--rank',str(rank),'--world','64'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank%16]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 errors=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_NEW_BASE_SYN_FEEDBACK_POOL',time=stamp(),scope=a.scope),True)

def gate(a):
 check_code();import numpy as np
 expected=read(BASE/'DATA.json')['indices']['SYN_TRAIN'][:(1 if a.scope=='DSW' else 64)];ids=[]
 for rank in range(1 if a.scope=='DSW' else 64):
  folder=BASE/f'base/synthetic/{a.scope}/workers/{rank:03d}';receipt=read(folder/'COMPLETE.json')
  for j in range(receipt['chunk_count']):
   z=np.load(read(folder/f'chunks/{j:04d}/COMPLETE.json')['result']['path']);assert z['components'].shape==(len(z['indices']),5,7) and np.isfinite(z['components']).all();ids+=z['indices'].tolist()
 assert sorted(ids)==sorted(expected);atomic(BASE/f'base/synthetic/{a.scope}_GATE.json',dict(status='PASS_B13_MIXED_NEW_BASE_SYN_FEEDBACK_DSW' if a.scope=='DSW' else 'PASS_B13_MIXED_NEW_BASE_SYN_FEEDBACK_REAL16',time=stamp(),scenes=len(ids),actual_NewBase=True,synthetic_observed_horizon_explicit=True),True)

def merge():
 environment('mixed_Base_population_merge');check_code();import numpy as np,torch
 meta=read(BASE/'DATA.json');size=len(meta['rows']);out=BASE/'base/behavior';out.mkdir(parents=True,exist_ok=False);plans=np.lib.format.open_memmap(out/'TRAJECTORIES.npy',mode='w+',dtype=np.float32,shape=(size,5,8,3));components=np.lib.format.open_memmap(out/'COMPONENTS.npy',mode='w+',dtype=np.float64,shape=(size,5,7));probe=np.lib.format.open_memmap(out/'PROBE.npy',mode='w+',dtype=np.float32,shape=(size,6,8,3));probe[:115434]=np.load(W/'1031-latent_selection_bottleneck_batch10/shared_assets/probe_noise/formal/draws.npy',mmap_mode='r');covered=np.zeros(size,bool)
 for pop in ['TRAIN','TUNE','TEST']:
  p=evaluation_path(pop);receipt=read(p/'COMPLETE.json');pack=np.load(receipt['result']['path']);ids=pack['indices'];assert set(ids)==set(meta['indices'][pop]);components[ids]=pack['components'];covered[ids]=True
  if 'trajectories' in pack.files:plans[ids]=pack['trajectories']
  else:
   for i in ids:plans[i]=np.load(read(p/f'cases/{i:06d}/COMPLETE.json')['arrays']['path'])['trajectories']
 for rank in range(64):
  folder=BASE/f'base/synthetic/formal/workers/{rank:03d}';receipt=read(folder/'COMPLETE.json')
  for j in range(receipt['chunk_count']):
   z=np.load(read(folder/f'chunks/{j:04d}/COMPLETE.json')['result']['path']);ids=z['indices'];assert not covered[ids].any();covered[ids]=True;plans[ids]=z['trajectories'];components[ids]=z['components'];probe[ids]=z['probe']
 assert covered.all();plans.flush();components.flush()
 probe.flush();rows=[]
 for pop in ['TRAIN','SYN_TRAIN','TUNE','TEST']:
  ii=np.array(meta['indices'][pop]);rows.append(dict(population=pop,scenes=len(ii),mean=float(np.array(components[ii,:,0]).mean()*100),metric='synthetic_observed4s5_5_2' if pop=='SYN_TRAIN' else 'official_real_PDMS'))
 atomic(BASE/'base/behavior/COMPLETE.json',dict(status='COMPLETE_B13_EXPANDED_NEW_BASE_TRUE_FEEDBACK',time=stamp(),scenes=size,trajectory_path=str(out/'TRAJECTORIES.npy'),components_path=str(out/'COMPONENTS.npy'),probe_path=str(out/'PROBE.npy'),rows=rows,base=ref(BASE/'base/COMPLETE.json'),no_metric_equivalence_claim=True,TEST_not_used_to_choose_Base=True),True);print('MIXED_NEW_BASE_FEEDBACK_MERGED',size,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['synthetic_worker','pool','gate','merge']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args();{'synthetic_worker':lambda:synthetic_worker(a),'pool':lambda:pool(a),'gate':lambda:gate(a),'merge':merge}[a.action]()
