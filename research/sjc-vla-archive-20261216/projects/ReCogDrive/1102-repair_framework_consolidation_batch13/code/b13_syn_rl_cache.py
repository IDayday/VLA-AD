"""Source-locked fresh VLM/projector cache, sharded to backfill available nodes."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage5_synthetic_rl'
def score_init():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('syn_cache_score/'+str(os.getpid()))
def worker(a):
 environment('syn_cache/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 from b13_syn_rl_input import RawEncoder,raw_features,case_folder,reward_group
 torch.set_num_threads(1);manifest=read(BASE/'resources/source_v2/DATA32.json');allrows=manifest['TRAIN']+manifest['SYN_HELD'];engineering=a.scope.startswith('real16');rows=(allrows[:32] if engineering else allrows)[a.rank::a.world];encoder=RawEncoder();out=BASE/'cache_workers'/a.scope/f'rank{a.rank:03d}';count=0;begin=time.monotonic();proof=[]
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer,concurrent.futures.ThreadPoolExecutor(1) as reader:
  pending=reader.submit(raw_features,rows[0]) if rows else None
  for j,row in enumerate(rows):
   pack=pending.result()
   if j+1<len(rows):pending=reader.submit(raw_features,rows[j+1])
   destination=case_folder(row)/'COMPLETE.json'
   if destination.exists() and not engineering:count+=1;continue
   values,identity=encoder.encode(row,pack,strict=engineering);future=scorer.submit(reward_group,dict(row=row,trajectories=[values['base_plan']]))
   baseline=future.result(timeout=600)[0]
   if destination.exists():
    old=read(destination);saved=np.load(old['result']['path']);assert np.array_equal(saved['z'],values['z']) and np.array_equal(saved['base_plan'],values['base_plan'])
   else:
    result=npz(case_folder(row)/'INPUT.npz',**values);atomic(destination,dict(status='COMPLETE_B13_SYN_FRESH_RAW_INPUT',time=stamp(),sample_id=row['sample_id'],row=row,result=result,identity=identity,projector_frozen=True,old_hidden_cache_used=False,native_S0_training_reward=baseline),True)
   reward_path=case_folder(row)/'NATIVE_REWARD.json'
   if not reward_path.exists():atomic(reward_path,dict(time=stamp(),training_reward=baseline,scoring_protocol='observed4s_EP10_TTC5_C2_not_benchmark'),True)
   count+=1
   if engineering:proof.append(identity)
   if count%10==0:atomic(out/'LIVE.json',dict(time=stamp(),done=count,total=len(rows),seconds=time.monotonic()-begin))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_SYN_RAW_CACHE_RANK',time=stamp(),rank=a.rank,world=a.world,scenes=count,strict_raw_replay_proof=proof,all_saved_values_finite=True),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=BASE/'cache_pools'/a.scope/f'{a.pool:02d}';out.mkdir(parents=True,exist_ok=True);children=[]
 for j,device in enumerate(devices):
  rank=a.pool*16+j;log=(out/f'rank{rank:03d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)];children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
 errors=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_SYN_RAW_CACHE_POOL',time=stamp(),pool=a.pool,scope=a.scope),True)
def gate():
 check_code();checks=[read(BASE/f'cache_workers/real16_r010/rank{k:03d}/COMPLETE.json') for k in range(16)];assert all(d['scenes']==2 and len(d['strict_raw_replay_proof'])==2 for d in checks)
 atomic(BASE/'engineering/RAW16_GATE.json',dict(status='PASS_B13_SYN_RAW_CACHE_REAL16',time=stamp(),all16_cards_two_fresh_cases_each=True,source=ref(BASE/'resources/source_v2/DATA32.json'),old_hidden_cache_consumed=False),True)
def accept():
 check_code();import numpy as np
 from b13_syn_rl_input import case_folder
 data=read(BASE/'resources/source_v2/DATA32.json');rows=data['TRAIN']+data['SYN_HELD'];index=[]
 for row in rows:
  path=case_folder(row)/'COMPLETE.json';d=read(path);assert d['sample_id']==row['sample_id'] and not d['old_hidden_cache_used'];index.append(dict(sample_id=row['sample_id'],complete=str(path),input=d['result']))
 for j in np.linspace(0,len(rows)-1,32).astype(int):
  z=np.load(index[j]['input']['path']);assert z['z'].ndim==2 and z['z'].shape[1]==384 and np.isfinite(z['z']).all() and z['aux'].shape==(24,)
 atomic(BASE/'cache/raw_v2/COMPLETE.json',dict(status='COMPLETE_B13_SYN_RAW_CACHE_ALL',time=stamp(),scenes=len(rows),TRAIN=len(data['TRAIN']),SYN_HELD=len(data['SYN_HELD']),index=index,source=ref(BASE/'resources/source_v2/DATA32.json'),all_case_finiteness_checked_at_write=True,acceptance_reopened_stratified_cases=32,all_from_current_raw_image=True),True);print('B13_SYN_RAW_CACHE_ACCEPTED',len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool','gate','accept']);p.add_argument('--scope',default='formal');p.add_argument('--pool',type=int,default=0);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args();{'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'accept':accept}[a.action]()
