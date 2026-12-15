"""Own-candidate true feedback for matched front-end controls; 32-scene output chunks."""
from b13_common import *
from b13_frontend_fit import BASE,PROGRAM
import argparse,pickle,itertools,concurrent.futures,multiprocessing

def location(library):return BASE/'feedback'/library

def prepare():
 check_code();import numpy as np
 meta=read(NV/'resources/DATA.json');truth=np.load(W/'1028-drivor_trajectory_selection_batch8/analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');train=np.array(meta['indices']['TRAIN']);failed=train[truth[train,0,0,0]<.7].tolist();normal=sorted([int(i) for i in train if truth[i,0,0,0]>=.7],key=lambda i:hashlib.sha256(('b13-front-normal|'+meta['rows'][i]['token']).encode()).hexdigest())[:8192];pack=read(BASE/'PAIRS.json');folds=pack['folds'];cases=[]
 for r in meta['rows']:
  row=dict(r);row['fold']=int(folds.get(row['session'],int(hashlib.sha256(row['session'].encode()).hexdigest()[:8],16)%5));cases.append(row)
 source=read(ROOT/'stage2_strength/L15/merged/COMPLETE.json');teacher=np.load(source['teacher_final']['path'])['indices'].tolist();atomic(BASE/'FEEDBACK_CASES.json',dict(status='READY_B13_FRONT_END_FULL_FEEDBACK_CASES',time=stamp(),cases=cases,OOF_indices=failed+normal,failures=len(failed),normal_reference=len(normal),failure_population_weight=len(failed)/len(train),teacher_indices=teacher,indices=meta['indices'],all_REAL_TRAIN_fit=True,OOF_no_TUNE_or_TEST=True,lambda_fixed=1.5,K=8,source=ref(BASE/'PAIRS.json'),fixed_native=ref(BASE/'fixed_native/COMPLETE.json')),True)

class Bank:
 def __init__(self,library,fold):
  import torch
  from b13_expert_fit import modules
  _,ops=modules();self.library=library;d=read(BASE/'libraries'/library/f'fold{fold}/COMPLETE.json');self.payload=pickle.loads(Path(d['artifact']['path']).read_bytes());self.models=[]
  for row in self.payload['experts']:
   saved=row['MLP'];model=ops.old.make_mlp(48,saved['seed'],'cpu');model.load_state_dict(saved['model']);model.eval().requires_grad_(False);self.models.append(model)
 def shifts(self,mean,dose=1.5):
  import torch,numpy as np
  p=self.payload;basis=p['basis'];D0=p['D0'];x=mean.astype(np.float64)@basis;out=[np.zeros(384,np.float32)]
  for family in ['centroid_D0','mlp']:
   for k,row in enumerate(p['experts']):
    if family=='centroid_D0':q=row['centroid_D0']
    else:
     saved=row['MLP'];z=torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
     with torch.no_grad():q=self.models[k](z)[0].numpy().astype(np.float64)*saved['D0']
    delta=(2*q)@basis.T;rms=np.sqrt(np.square(delta).mean());delta*=min(1.,2*D0/max(float(rms),1e-20));out.append((delta*dose).astype(np.float32))
  return np.stack(out)

def canonical(library,fold):
 import numpy as np
 from scipy.optimize import linear_sum_assignment
 p=pickle.loads(Path(read(BASE/'libraries'/library/f'fold{fold}/COMPLETE.json')['artifact']['path']).read_bytes());centers=np.asarray(p['cluster']['centers']);anchors=np.random.default_rng(2026111334).normal(size=(8,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True)
 # Random groups have no spherical-kmeans centers: use only their own fit rows.
 if library.startswith('E2_'):
  arrays=np.load(read(BASE/'PAIRS.json')['artifact']['path']);take=p['fit_indices'];d=arrays['teacher'][take]-arrays['base'][take];d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12);centers=np.stack([d[p['cluster']['labels']==k].mean(0) for k in range(8)]);centers/=np.maximum(np.linalg.norm(centers,axis=1,keepdims=True),1e-12)
 rows,columns=linear_sum_assignment(-(anchors@centers.T));assert np.array_equal(rows,np.arange(8));return columns.tolist()

def worker(a):
 environment(f'frontend_feedback/{a.library}/{a.scope}/{a.rank}');check_code();import numpy as np,torch
 from b13_il_library import Inputs
 from b10_driver_teacher import load_head,sample_chain
 from b13_strength_collect import score,score_init,FIELDS
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;manifest=read(BASE/'FEEDBACK_CASES.json');oof=a.scope in ['OOF','DSW_OOF','real16OOF'];ids=manifest['OOF_indices'] if oof else list(range(115434));ids=ids[:1] if a.scope.startswith('DSW') else ids[:64] if a.scope.startswith('real16') else ids;ids=ids[a.rank::a.world];root=location(a.library)/a.scope/f'workers/{a.rank:03d}';native=load_head().requires_grad_(False);reader=Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');old_plans=np.load(W/'1028-drivor_trajectory_selection_batch8/cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r');old_truth=np.load(W/'1028-drivor_trajectory_selection_batch8/analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');orientation=a.library.startswith('ORIENT_R');fixed=a.library.startswith(('R6_','E4_'));assert not (fixed and oof);banks={};selection=read(location(a.library)/'BANK_SELECTION.json') if not oof and not fixed and not orientation else None;teacher=set(manifest['teacher_indices']);old_delta=None;fixed_vectors=None
 if fixed:
  proof=read(BASE/'fixed_native/COMPLETE.json');fixed_vectors=next(p['fixed'] for p in pickle.loads(Path(proof['banks']['path']).read_bytes()) if p['name']==a.library)
 if a.library.startswith('R6_'):
  parent=read(ROOT/'stage2_strength/L15/merged/COMPLETE.json');parent_plans=np.load(parent['trajectories']['path'],mmap_mode='r');parent_truth=np.load(parent['components']['path'],mmap_mode='r');parent_teacher=np.load(parent['teacher_final']['path']);teacher_where={int(i):j for j,i in enumerate(parent_teacher['indices'])};old_delta=np.load(W/'1027-route_information_diagnosis_batch7/stage3/cache/states_v1/DELTAS384.npy',mmap_mode='r')
 orientation_state=orientation_assets(a.library) if orientation else None
 begin=time.monotonic();count=17 if oof else 9
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer,concurrent.futures.ThreadPoolExecutor(1) as prefetch:
  for chunk,first in enumerate(range(0,len(ids),32)):
   dest=root/f'chunks/{chunk:04d}';batch=ids[first:first+32]
   if (dest/'COMPLETE.json').exists():continue
   plans=np.zeros((len(batch),count,5,8,3),np.float32);values=np.zeros((len(batch),count,5,7),np.float64);deltas=np.zeros((len(batch),count,384),np.float32);targets=np.zeros((len(batch),count,8,3),np.float32);jobs=[];reused_indices=[];future=prefetch.submit(reader.one,batch[0])
   for j,i in enumerate(batch):
    c=manifest['cases'][i];data=future.result()
    if j+1<len(batch):future=prefetch.submit(reader.one,batch[j+1])
    z=torch.tensor(data['z'],device='cuda')[None];mask=torch.tensor(data['mask'],device='cuda');aux=torch.tensor(data['aux'],device='cuda')[None];values[j,0]=old_truth[i,0];plans[j,0]=old_plans[i,0];columns=list(range(1,count))
    if orientation:
     deltas[j]=orientation_delta(i,orientation_state)
     cached=orientation_state['folder']/f'formal/cases/{i:06d}/COMPLETE.json'
     if a.scope=='full' and i in orientation_state['evaluation_indices'] and cached.exists():
      prior=read(cached);assert prior['selection']==orientation_state['selection'] and prior['lambda_fixed']==1.5
      saved=np.load(prior['arrays']['path']);assert abs(saved['delta']-deltas[j]).max()<2e-5 and np.array_equal(saved['components'][0],old_truth[i,0])
      assert i not in teacher;plans[j]=saved['trajectories'];values[j]=saved['components'];reused_indices.append(i);continue
    elif fixed:
     deltas[j]=fixed_vectors
     if a.library.startswith('R6_'):
      deltas[j]=np.array(old_delta[i],np.float32)*np.float32(1.5);deltas[j,[3,7]]=fixed_vectors[[3,7]];plans[j]=parent_plans[i];values[j]=parent_truth[i];columns=[3,7]
      if i in teacher_where:targets[j]=parent_teacher['final_states'][teacher_where[i]]
    else:
     fold=c['fold'] if oof else -1
     if fold not in banks:banks[fold]=Bank(a.library,fold)
     raw=banks[fold].shifts(data['z'][data['mask']].mean(0));deltas[j]=raw if oof else raw[selection['slots']]
    with torch.no_grad():
     if j==0:
      actual=sample_chain(native,z,aux,c['token'],noise=0)[1].cpu().numpy();assert np.max(abs(actual-plans[j,0,0]))<2e-4
     if i in teacher:targets[j,0]=native.norm_odo(torch.tensor(plans[j,0,0],device='cuda')).cpu().numpy()
     for k in columns:
      edited=z+mask[None,:,None].float()*torch.tensor(deltas[j,k],device='cuda')[None,None]
      for n in range(5):
       states,plan=sample_chain(native,edited,aux,c['token'],noise=n);plans[j,k,n]=plan.cpu().numpy()
       if n==0 and i in teacher:targets[j,k]=states[2].cpu().numpy()
    metric=c['metric_cache'];legacy='/mnt/sjc_workspace/ReCogDrive/'
    if metric.startswith(legacy):metric=str(W/metric[len(legacy):])
    jobs.append((j,columns,scorer.submit(score,dict(token=c['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=[dict(arm=str(k),seed_index=n,trajectory=plans[j,k,n].tolist()) for k in columns for n in range(5)]))))
   for j,columns,future in jobs:
    feedback=future.result(timeout=3600);assert len(feedback)==len(columns)*5
    for r in feedback:values[j,int(r['arm']),int(r['seed_index'])]=[r['score'][field] for field in FIELDS]
   assert all(np.isfinite(v).all() for v in [plans,values,deltas,targets]);artifact=npz(dest/'OUTPUTS.npz',indices=np.array(batch),trajectories=plans,components=values,delta=deltas,teacher_final=targets,is_teacher=np.array([i in teacher for i in batch]));atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_FRONT_END_FEEDBACK_CHUNK',time=stamp(),library=a.library,scope=a.scope,scenes=len(batch),result=artifact,source_manifest=ref(BASE/'FEEDBACK_CASES.json'),R6_original_unchanged_columns_reused=a.library.startswith('R6_'),actual_recomputed_columns=columns if len(reused_indices)<len(batch) else [],reused_evaluation_indices=reused_indices),True);atomic(root/'LIVE.json',dict(time=stamp(),done=first+len(batch),total=len(ids),seconds=time.monotonic()-begin))
 atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_FRONT_END_FEEDBACK_RANK',time=stamp(),library=a.library,scope=a.scope,rank=a.rank,world=a.world,scenes=len(ids),chunk_count=(len(ids)+31)//32,not_ordinary_selection=True),True)
 if a.scope.startswith('DSW'):atomic(location(a.library)/f'{a.scope}_GATE.json',dict(status='PASS_B13_FRONT_END_FEEDBACK_DSW',time=stamp(),library=a.library,candidates=count,noises=5,scope=a.scope),True)

def chunks(library,scope,world):
 for rank in range(world):
  path=location(library)/scope/f'workers/{rank:03d}';receipt=read(path/'COMPLETE.json')
  for chunk in range(receipt['chunk_count']):yield read(path/f'chunks/{chunk:04d}/COMPLETE.json')

def select(a):
 check_code();import numpy as np
 m=read(BASE/'FEEDBACK_CASES.json');permutations={f:canonical(a.library,f) for f in [-1,0,1,2,3,4]};scores={}
 for receipt in chunks(a.library,'OOF',a.world):
  z=np.load(receipt['result']['path'])
  for j,i in enumerate(z['indices']):
   i=int(i);p=permutations[m['cases'][i]['fold']];columns=[0]+[1+k for k in p]+[9+k for k in p];scores[i]=z['components'][j,:, :,0].mean(1)[columns]*100
 assert set(scores)==set(m['OOF_indices']);values=np.stack([scores[i] for i in m['OOF_indices']]);weights=np.r_[np.full(m['failures'],m['failure_population_weight']/m['failures']),np.full(m['normal_reference'],(1-m['failure_population_weight'])/m['normal_reference'])];assert abs(weights.sum()-1)<1e-10;best=None
 for bits in itertools.product([0,1],repeat=8):
  slots=[0]+[1+k+8*bits[k] for k in range(8)];gain=float((values[:,slots].max(1)-values[:,0])@weights)
  if best is None or gain>best[0]:best=(gain,list(bits))
 full=permutations[-1];slots=[0]+[1+full[k]+8*best[1][k] for k in range(8)];artifact=npz(location(a.library)/'OOF_RESPONSE_MATRIX.npz',indices=np.array(m['OOF_indices']),PDMS=values,weights=weights);atomic(location(a.library)/'BANK_SELECTION.json',dict(status='FROZEN_B13_FRONT_END_OPERATOR_BANK',time=stamp(),library=a.library,slots=slots,families=['mlp' if v else 'centroid_D0' for v in best[1]],permutations={str(k):v for k,v in permutations.items()},weighted_TRAIN_OOF_Oracle_gain=best[0],source=artifact,uses_TUNE_or_TEST=False,search_count=256,same_menu_and_budget_for_E1_E2_E3=True),True)

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=location(a.library)/a.scope/f'pools/{a.pool:02d}';out.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  rank=a.pool*64+j;log=(out/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--library',a.library,'--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 errors=[]
 for child,log,rank in children:
  code=child.wait();log.close()
  if code:errors.append(dict(rank=rank,returncode=code))
 assert not errors,errors;atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_FRONT_END_FEEDBACK_POOL',time=stamp(),library=a.library,scope=a.scope,pool=a.pool),True)

def gate(a):
 check_code();import numpy as np
 manifest=read(BASE/'FEEDBACK_CASES.json');oof=a.scope.endswith('OOF');expected=(manifest['OOF_indices'] if oof else list(range(115434)))[:64];actual=[];count=17 if oof else 9
 for receipt in chunks(a.library,a.scope,64):
  z=np.load(receipt['result']['path']);ids=z['indices'];actual+=ids.tolist();assert z['components'].shape==(len(ids),count,5,7) and z['delta'].shape==(len(ids),count,384) and z['trajectories'].shape==(len(ids),count,5,8,3) and np.isfinite(z['components']).all();assert np.array_equal(z['delta'][:,0],np.zeros((len(ids),384),np.float32))
 assert sorted(actual)==sorted(expected);atomic(location(a.library)/(a.scope+'_GATE.json'),dict(status='PASS_B13_FRONT_END_TRUE_FEEDBACK_REAL16',time=stamp(),library=a.library,scope=a.scope,scenes=64,all_candidates_five_noises=True,training_not_stacked=True),True)

def merge(a):
 check_code();import numpy as np
 manifest=read(BASE/'FEEDBACK_CASES.json');out=location(a.library)/'merged/v1';out.mkdir(parents=True,exist_ok=False);delta=np.lib.format.open_memmap(out/'DELTA.npy',mode='w+',dtype=np.float32,shape=(115434,9,384));plans=np.lib.format.open_memmap(out/'TRAJECTORIES.npy',mode='w+',dtype=np.float32,shape=(115434,9,5,8,3));scores=np.lib.format.open_memmap(out/'COMPONENTS.npy',mode='w+',dtype=np.float64,shape=(115434,9,5,7));teacher=np.array(manifest['teacher_indices']);teacher_where={int(i):j for j,i in enumerate(teacher)};targets=np.zeros((len(teacher),9,8,3),np.float32);covered=np.zeros(115434,bool)
 for receipt in chunks(a.library,'full',a.world):
  z=np.load(receipt['result']['path']);ids=z['indices'];assert not covered[ids].any();covered[ids]=True;delta[ids]=z['delta'];plans[ids]=z['trajectories'];scores[ids]=z['components']
  for j,i in enumerate(ids):
   if i in teacher_where:assert z['is_teacher'][j];targets[teacher_where[int(i)]]=z['teacher_final'][j]
 assert covered.all() and np.isfinite(targets).all();delta.flush();plans.flush();scores.flush();artifact=npz(out/'TEACHER32.npz',indices=teacher,final_states=targets);rows=[]
 for pop in ['TRAIN','TUNE','TEST']:
  ids=np.array(manifest['indices'][pop]);values=np.array(scores[ids,...,0]).mean(2)*100;rows.append(dict(population=pop,scenes=len(ids),Base_PDMS=float(values[:,0].mean()),Oracle_PDMS=float(values.max(1).mean()),Oracle_delta=float((values.max(1)-values[:,0]).mean()),forced_mean_expert_delta=float((values[:,1:].mean(1)-values[:,0]).mean())))
 atomic(location(a.library)/'merged/COMPLETE.json',dict(status='COMPLETE_B13_FRONT_END_FULL_TRUE_BEHAVIOR',time=stamp(),library=a.library,scenes=115434,teacher_final=artifact,delta_path=str(out/'DELTA.npy'),trajectory_path=str(out/'TRAJECTORIES.npy'),components_path=str(out/'COMPONENTS.npy'),rows=rows,actual_five_noise_feedback=True,ordinary_students_not_yet_trained=True),True);print('FRONT_END_FULL_BEHAVIOR_COMPLETE',a.library,flush=True)

from b13_space_e2e import Bank,orientation_assets,orientation_delta

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','select','pool','gate','merge']);p.add_argument('--library');p.add_argument('--scope',default='full');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'select':lambda:select(a),'pool':lambda:pool(a),'gate':lambda:gate(a),'merge':lambda:merge(a)}[a.action]()
