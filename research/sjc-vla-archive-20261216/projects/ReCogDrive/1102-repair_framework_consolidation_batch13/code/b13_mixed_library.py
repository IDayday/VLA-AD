"""Real plus synthetic OOF library selection and new-Base full candidate feedback."""
from b13_common import *
from b13_mixed_base import BASE,head
import argparse,pickle,itertools,concurrent.futures,multiprocessing
LIB=BASE/'library'
K=8;DOSE=1.5;FIT_ROOT=BASE/'expert_fitting'

def fitfolder(fold):return (FIT_ROOT if K==8 else FIT_ROOT/f'K{K}')/f'fold{fold}'

def prepare():
 environment('mixed_library_manifest');check_code();import numpy as np
 from b13_native_inputs import synthetic_folder
 from b13_syn_rl_input import metric
 meta=read(BASE/'DATA.json');fit=read(BASE/'expert_fitting/PAIRS.json');behavior=read(BASE/'base/behavior/COMPLETE.json');truth=np.load(behavior['components_path'],mmap_mode='r');cases=[]
 for row in meta['rows']:
  c=dict(row);c['fold']=int(fit['folds'].get(c['session'],int(hashlib.sha256(c['session'].encode()).hexdigest()[:8],16)%5));c['is_S0_failure']=bool(truth[c['global_index'],0,0]<.7)
  if c['domain']=='SYNTHETIC':c['token']=read(synthetic_folder(c)/'COMPLETE.json')['identity']['token'];c['metric_cache']=metric(c)
  old='/mnt/sjc_workspace/ReCogDrive/'
  if c['metric_cache'].startswith(old):c['metric_cache']=str(W/c['metric_cache'][len(old):])
  cases.append(c)
 train=meta['indices']['TRAIN_ALL'];failed=[i for i in train if cases[i]['is_S0_failure']];normal=sorted([i for i in train if not cases[i]['is_S0_failure']],key=lambda i:hashlib.sha256(('b13-mixed-normal|'+cases[i]['identity']).encode()).hexdigest())[:8192];oof=failed+normal;panel=[]
 for domain in ['REAL_REPLAY','SYNTHETIC']:panel += [i for i in oof if cases[i]['domain']==domain][:32]
 assert len(panel)==64 and len(set(panel))==64;atomic(LIB/'CASES.json',dict(status='READY_B13_MIXED_LIBRARY_OOF_AND_FULL',time=stamp(),cases=cases,OOF_indices=oof,OOF_engineering=panel,full_engineering=panel,failures=len(failed),normal_reference=len(normal),failure_population_weight=len(failed)/len(train),expanded_training_scenes=len(train),teacher_indices=meta['teacher_indices'],indices=meta['indices'],same_source_fold_across_domains=True,only_TRAIN_ALL_for_operator_selection=True,lambda_fixed=1.5,K=8,source=ref(BASE/'DATA.json')),True)

class Bank:
 def __init__(self,fold):
  import torch
  from b13_expert_fit import modules
  _,ops=modules();self.payload=pickle.loads(Path(read(fitfolder(fold)/'COMPLETE.json')['artifact']['path']).read_bytes());self.models=[];assert len(self.payload['experts'])==K
  for row in self.payload['experts']:
   saved=row['MLP'];model=ops.old.make_mlp(48,saved['seed'],'cpu');model.load_state_dict(saved['model']);model.eval().requires_grad_(False);self.models.append(model)
 def shifts(self,mean,dose=1.5):
  from b13_frontend_feedback import Bank as Kernel
  return Kernel.shifts(self,mean,dose=dose)

def permutation(fold):
 import numpy as np
 from scipy.optimize import linear_sum_assignment
 p=pickle.loads(Path(read(fitfolder(fold)/'COMPLETE.json')['artifact']['path']).read_bytes());anchors=np.random.default_rng(2026111326+K).normal(size=(K,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True);rows,cols=linear_sum_assignment(-(anchors@np.asarray(p['cluster']['centers']).T));assert np.array_equal(rows,np.arange(K));return cols.tolist()

def worker(a):
 environment(f'mixed_library/{a.scope}/{a.rank}');check_code();import numpy as np,torch
 from b13_il_library import Inputs
 from b10_driver_teacher import sample_chain
 from b13_mixed_feedback import score,score_init,FIELDS
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;manifest=read(LIB/'CASES.json');oof=a.scope in ['DSW_OOF','real16OOF','OOF'];ids=manifest['OOF_indices'] if oof else list(range(len(manifest['cases'])))
 if a.scope.startswith('DSW'):ids=[next(i for i in ids if manifest['cases'][i]['domain']==domain) for domain in sorted({manifest['cases'][i]['domain'] for i in ids})]
 elif a.scope.startswith('real16'):ids=manifest['OOF_engineering'] if oof else manifest['full_engineering']
 ids=ids[a.rank::a.world];model=head();reader=Inputs(BASE/'input_cache/COMPLETE.json');behavior=read(BASE/'base/behavior/COMPLETE.json');native_plans=np.load(behavior['trajectory_path'],mmap_mode='r');native_values=np.load(behavior['components_path'],mmap_mode='r');teacher=set(manifest['teacher_indices']);banks={};selection=read(LIB/'BANK_SELECTION.json') if not oof else None;count=2*K+1 if oof else K+1;out=LIB/a.scope/f'workers/{a.rank:03d}';begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring,concurrent.futures.ThreadPoolExecutor(1) as prefetch:
  for chunk,first in enumerate(range(0,len(ids),32)):
   batch=ids[first:first+32];dest=out/f'chunks/{chunk:04d}'
   if (dest/'COMPLETE.json').exists():continue
   plans=np.zeros((len(batch),count,5,8,3),np.float32);values=np.zeros((len(batch),count,5,7),np.float64);delta=np.zeros((len(batch),count,384),np.float32);targets=np.zeros((len(batch),count,8,3),np.float32);future=prefetch.submit(reader.one,batch[0]);jobs=[]
   for j,i in enumerate(batch):
    case=manifest['cases'][i];entry=future.result()
    if j+1<len(batch):future=prefetch.submit(reader.one,batch[j+1])
    fold=case['fold'] if oof else -1
    if fold not in banks:banks[fold]=Bank(fold)
    candidates=banks[fold].shifts(entry['z'][entry['mask']].mean(0),1.5 if oof else DOSE);delta[j]=candidates if oof else candidates[selection['slots']];z=torch.tensor(entry['z'],device='cuda')[None];mask=torch.tensor(entry['mask'],device='cuda');aux=torch.tensor(entry['aux'],device='cuda')[None];plans[j,0]=native_plans[i];values[j,0]=native_values[i]
    with torch.no_grad():
     if j==0:
      original=sample_chain(model,z,aux,case['token'],noise=0)[1].cpu().numpy();assert np.max(abs(original-plans[j,0,0]))<2e-4
     if i in teacher:targets[j,0]=model.norm_odo(torch.tensor(plans[j,0,0],device='cuda')).cpu().numpy()
     for k in range(1,count):
      edited=z+mask[None,:,None].float()*torch.tensor(delta[j,k],device='cuda')[None,None]
      for n in range(5):
       states,plan=sample_chain(model,edited,aux,case['token'],noise=n);plans[j,k,n]=plan.cpu().numpy()
       if n==0 and i in teacher:targets[j,k]=states[2].cpu().numpy()
    jobs.append((j,scoring.submit(score,dict(row=case,token=case['token'],metric_cache=case['metric_cache'],metric_sha256=sha(case['metric_cache']),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=[dict(arm=str(k),seed_index=n,trajectory=plans[j,k,n].tolist()) for k in range(1,count) for n in range(5)]))))
   for j,future in jobs:
    feedback=future.result(timeout=3600);assert len(feedback)==(count-1)*5
    for r in feedback:values[j,int(r['arm']),int(r['seed_index'])]=[r['score'][field] for field in FIELDS]
   assert all(np.isfinite(v).all() for v in [plans,values,delta,targets]);artifact=npz(dest/'OUTPUTS.npz',indices=np.array(batch),trajectories=plans,components=values,delta=delta,teacher_final=targets,is_teacher=np.array([i in teacher for i in batch]));atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_CHUNK',time=stamp(),scope=a.scope,result=artifact,scenes=len(batch),own_Base=ref(BASE/'base/COMPLETE.json'),separate_domain_evaluator=True),True);atomic(out/'LIVE.json',dict(time=stamp(),done=first+len(batch),total=len(ids),seconds=time.monotonic()-begin))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_RANK',time=stamp(),scope=a.scope,rank=a.rank,scenes=len(ids),chunk_count=(len(ids)+31)//32),True)

def chunks(scope,world):
 for rank in range(world):
  folder=LIB/scope/f'workers/{rank:03d}';receipt=read(folder/'COMPLETE.json')
  for j in range(receipt['chunk_count']):yield read(folder/f'chunks/{j:04d}/COMPLETE.json')

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=LIB/a.scope/f'pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  rank=a.pool*64+j;log=(folder/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 errors=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)

def gate(a):
 check_code();import numpy as np
 m=read(LIB/'CASES.json');oof=a.scope.endswith('OOF');ids=m['OOF_indices'] if oof else list(range(len(m['cases'])))
 if a.scope.startswith('DSW'):ids=[next(i for i in ids if m['cases'][i]['domain']==domain) for domain in sorted({m['cases'][i]['domain'] for i in ids})]
 else:ids=m['OOF_engineering'] if oof else m['full_engineering']
 actual=[];count=2*K+1 if oof else K+1
 for d in chunks(a.scope,1 if a.scope.startswith('DSW') else 64):
  z=np.load(d['result']['path']);actual+=z['indices'].tolist();assert z['components'].shape==(len(z['indices']),count,5,7) and np.isfinite(z['components']).all() and np.isfinite(z['delta']).all()
 assert sorted(ids)==sorted(actual);domains=sorted({m['cases'][i]['domain'] for i in ids});atomic(LIB/(a.scope+'_GATE.json'),dict(status='PASS_B13_MIXED_LIBRARY_DSW' if a.scope.startswith('DSW') else 'PASS_B13_MIXED_LIBRARY_REAL16',time=stamp(),scope=a.scope,scenes=len(ids),observed_domains=domains,both_domains_covered=len(domains)>1,actual_own_Base=True,K=K,dose=DOSE),True)

def select(a):
 check_code();import numpy as np
 m=read(LIB/'CASES.json');permutations={f:permutation(f) for f in [-1,0,1,2,3,4]};scores={}
 for receipt in chunks('OOF',a.world):
  z=np.load(receipt['result']['path'])
  for j,i in enumerate(z['indices']):
   i=int(i);p=permutations[m['cases'][i]['fold']];scores[i]=z['components'][j,...,0].mean(1)[[0]+[1+k for k in p]+[1+K+k for k in p]]*100
 assert set(scores)==set(m['OOF_indices']);values=np.stack([scores[i] for i in m['OOF_indices']]);weights=np.r_[np.full(m['failures'],m['failure_population_weight']/m['failures']),np.full(m['normal_reference'],(1-m['failure_population_weight'])/m['normal_reference'])];assert abs(weights.sum()-1)<1e-10;best=None
 for bits in itertools.product([0,1],repeat=K):
  slots=[0]+[1+k+K*bits[k] for k in range(K)];gain=float((values[:,slots].max(1)-values[:,0])@weights)
  if best is None or gain>best[0]:best=(gain,list(bits))
 p=permutations[-1];artifact=npz(LIB/'OOF_MATRIX.npz',indices=np.array(m['OOF_indices']),PDMS=values,weights=weights);atomic(LIB/'BANK_SELECTION.json',dict(status='FROZEN_B13_MIXED_NEW_BASE_OPERATOR_BANK',time=stamp(),slots=[0]+[1+p[k]+K*best[1][k] for k in range(K)],families=['mlp' if b else 'centroid_D0' for b in best[1]],K=K,lambda_fixed=1.5,weighted_expanded_TRAIN_OOF_Oracle_gain=best[0],real_and_synthetic_natural_scene_weight=bool(m['indices'].get('SYN_TRAIN',[])),natural_scene_weight=True,permutations={str(k):v for k,v in permutations.items()},source=artifact,uses_TUNE_or_TEST=False,not_an_ordinary_score=True),True)

def merge(a):
 check_code();import numpy as np
 m=read(LIB/'CASES.json');size=len(m['cases']);out=LIB/'merged/v1';out.mkdir(parents=True,exist_ok=False);delta=np.lib.format.open_memmap(out/'DELTA.npy',mode='w+',dtype=np.float32,shape=(size,K+1,384));plans=np.lib.format.open_memmap(out/'TRAJECTORIES.npy',mode='w+',dtype=np.float32,shape=(size,K+1,5,8,3));values=np.lib.format.open_memmap(out/'COMPONENTS.npy',mode='w+',dtype=np.float64,shape=(size,K+1,5,7));teacher=np.array(m['teacher_indices']);where={int(i):j for j,i in enumerate(teacher)};targets=np.zeros((len(teacher),K+1,8,3),np.float32);covered=np.zeros(size,bool)
 for receipt in chunks('full',a.world):
  z=np.load(receipt['result']['path']);ids=z['indices'];assert not covered[ids].any();covered[ids]=True;delta[ids]=z['delta'];plans[ids]=z['trajectories'];values[ids]=z['components']
  for j,i in enumerate(ids):
   if int(i) in where:assert z['is_teacher'][j];targets[where[int(i)]]=z['teacher_final'][j]
 assert covered.all() and np.isfinite(targets).all();delta.flush();plans.flush();values.flush();teacher_artifact=npz(out/'TEACHER.npz',indices=teacher,final_states=targets);rows=[]
 for pop in ['TRAIN','SYN_TRAIN','TUNE','TEST']:
  ids=np.array(m['indices'].get(pop,[]),np.int64)
  if len(ids)==0:continue
  scores=np.array(values[ids,...,0]).mean(2)*100;rows.append(dict(population=pop,scenes=len(ids),Base_PDMS=float(scores[:,0].mean()),Oracle_PDMS=float(scores.max(1).mean()),Oracle_delta=float((scores.max(1)-scores[:,0]).mean()),metric='synthetic_observed_proxy5_5_2' if pop=='SYN_TRAIN' else 'official_real_PDMS'))
 atomic(LIB/'merged/COMPLETE.json',dict(status='COMPLETE_B13_EXPANDED_NEW_BASE_FULL_REPAIR_BEHAVIOR',time=stamp(),scenes=size,K=K,lambda_fixed=DOSE,delta_path=str(out/'DELTA.npy'),trajectory_path=str(out/'TRAJECTORIES.npy'),components_path=str(out/'COMPONENTS.npy'),teacher_final=teacher_artifact,teacher_count=len(teacher),rows=rows,both_domains_used_for_construction=bool(m['indices'].get('SYN_TRAIN',[])),ordinary_model_not_yet_trained=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','select','merge']);p.add_argument('--scope',default='full');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':lambda:gate(a),'select':lambda:select(a),'merge':lambda:merge(a)}[a.action]()
