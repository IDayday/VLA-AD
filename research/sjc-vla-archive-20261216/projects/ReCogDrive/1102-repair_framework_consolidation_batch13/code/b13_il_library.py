"""All-failure and normal-reference OOF operator feedback, shared IL experts, no online GT."""
from b13_common import *
import argparse,pickle,concurrent.futures,multiprocessing,collections
FIT=RUN/'expert_fitting/v2';BASE=RUN/'library_search/v1';FIELDS=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','driving_direction_compliance','history_comfort']
def fitfolder(K,fold):return (FIT if K==8 else FIT/f'K{K}')/f'fold{fold}'
class Inputs:
 def __init__(self,proof=None):
  import numpy as np
  d=read(proof or RUN/'input_cache_post/v1/COMPLETE.json');self.mapping=np.load(d['mapping'],mmap_mode='r');self.paths=d['shards'];self.opened=collections.OrderedDict()
 def one(self,i):
  import numpy as np
  shard,offset=self.mapping[i];shard=int(shard)
  if shard not in self.opened:
   p=Path(self.paths[shard]);self.opened[shard]={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ['z','mask','aux']}
   if len(self.opened)>24:self.opened.popitem(last=False)
  return {k:np.array(v[offset]) for k,v in self.opened[shard].items()}
class Bank:
 def __init__(self,K,fold):
  import torch
  from b13_expert_fit import modules
  _,ops=modules();self.K=K;d=read(fitfolder(K,fold)/'COMPLETE.json');self.payload=pickle.loads(Path(d['artifact']['path']).read_bytes());self.models=[]
  for e in self.payload['experts']:
   saved=e['MLP'];m=ops.old.make_mlp(48,saved['seed'],'cpu');m.load_state_dict(saved['model']);m.eval().requires_grad_(False);self.models.append(m)
 def shifts(self,mean,dose=1.5):
  import torch,numpy as np
  b=self.payload['basis'];x=mean.astype(np.float64)@b;out=[np.zeros(384,np.float32)];D0=self.payload['D0']
  for method in ['centroid_D0','mlp']:
   for j,e in enumerate(self.payload['experts']):
    if method=='centroid_D0':q=e['centroid_D0'].copy()
    else:
     saved=e['MLP'];input=torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
     with torch.no_grad():q=self.models[j](input)[0].numpy().astype(np.float64)*saved['D0']
    delta=(2.*q)@b.T;norm=np.linalg.norm(delta)/np.sqrt(384.);delta*=min(1.,2*D0/max(float(norm),1e-20));out.append((dose*delta).astype(np.float32))
  result=np.stack(out);assert result.shape==(2*self.K+1,384) and np.isfinite(result).all();return result
def head():
 import torch
 from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
 proof=read(RUN/'behavior_teacher/COMPLETE.json');saved=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False);m=ReCogDriveDiffusionPlanner(saved['config']);m.load_state_dict(saved['state'],strict=True);return m.float().cuda().eval().requires_grad_(False)
def prepare():
 environment('IL_library_prepare','v2');check_code();import pandas as pd,numpy as np
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
 meta=read(NV/'resources/DATA.json');summary=read(IL/'summary/TRAIN/COMPLETE.json')['rows'];frames=[]
 for n in range(5):
  row=next(r for r in summary if r['noise']==n);frames.append(pd.read_csv(row['CSV']['path'],float_precision='round_trip').set_index('index'))
 ids=np.array(meta['indices']['TRAIN']);s0=frames[0].loc[ids,'score'].to_numpy()*100;failed=ids[s0<70];normal=ids[s0>=70];normal=np.array(sorted(normal,key=lambda i:hashlib.sha256(('b13-IL-normal|'+meta['rows'][int(i)]['token']).encode()).hexdigest())[:8192]);evaluation=np.r_[failed,normal];assert len(failed)==3926 and len(normal)==8192
 mapping=infer_start_adjacent_mapping(frames[0].reset_index());following={v:k for k,v in mapping.items()};payload=pickle.loads(Path(read(fitfolder(8,0)/'COMPLETE.json')['artifact']['path']).read_bytes());folds=payload['folds'];cases=[]
 def one(i):
  case=dict(meta['rows'][int(i)],population='TRAIN');d=read(IL/'scores/TRAIN'/case['token']/'COMPLETE.json');case.update(cache=d['cache'],previous=mapping.get(case['token']),following=following.get(case['token']),fold=int(folds.get(case['session'],int(hashlib.sha256(case['session'].encode()).hexdigest()[:8],16)%5)),baseline_ePDMS_S0=float(frames[0].loc[i,'score']*100),base_own=[float(f.loc[i,'score']*100) for f in frames],base_components=[[float(f.loc[i,k]) for k in FIELDS] for f in frames],is_S0_failure=bool(frames[0].loc[i,'score']<.7));return case
 with concurrent.futures.ThreadPoolExecutor(32) as pool:cases=list(pool.map(one,evaluation.tolist()))
 atomic(BASE/'CASES.json',dict(status='READY_B13_IL_OOF_ALL_FAILURE_AND_NORMAL',time=stamp(),cases=cases,scenes=len(cases),failures=len(failed),normal_reference=len(normal),failure_population_weight=len(failed)/len(ids),normal_population_weight=1-len(failed)/len(ids),K_menu=[7,8,9,10],native_alpha=2.,native_cap_D0=2.,screening_dose=1.5,strength_menu=[1.,1.5,2.],families=['centroid_D0','mlp'],only_TRAIN=True,not_joint_policy_or_Oracle=True),True)
def worker(a):
 environment(f'IL_library/{a.scope}/K{a.K}/{a.rank}');check_code();import numpy as np,torch
 from b10_driver_teacher import sample_chain
 from b13_v2_metric import initialize,score
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;model=head();inputs=Inputs();manifest=read(BASE/'CASES.json');cases=manifest['cases'];cases=cases[:1] if a.scope=='DSW' else cases[:64] if a.scope=='real16' else cases;cases=cases[a.rank::a.world];root=BASE/f'K{a.K}'/a.scope;banks={};begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as scorer,concurrent.futures.ThreadPoolExecutor(1) as writer:
  pending=[]
  def commit(case,plans,shifts,future):
   feedback=future.result(timeout=1800);marginal=np.zeros((2*a.K+1,5),np.float64);own=np.zeros_like(marginal);components=np.zeros((2*a.K+1,5,6),np.float64);own[0]=case['base_own'];components[0]=case['base_components']
   for r in feedback:
    k=int(r['arm']);n=r['noise'];assert abs(r['baseline_ePDMS']-case['base_own'][n])<1e-8;marginal[k,n]=r['population_marginal_scaled'];own[k,n]=r['conditional_ePDMS'];components[k,n]=[r['components'][f] for f in FIELDS]
   artifact=npz(root/'cases'/case['token']/'OUTPUTS.npz',marginal=marginal,conditional_own=own,components=components,trajectories=plans,delta=shifts);atomic(root/'cases'/case['token']/'COMPLETE.json',dict(status='COMPLETE_B13_IL_OOF_OPERATOR_RESPONSE',time=stamp(),index=case['global_index'],token=case['token'],fold=case['fold'],K=a.K,arrays=artifact,scope=a.scope,only_TRAIN=True,source=ref(fitfolder(a.K,case['fold'])/'COMPLETE.json')),True)
  for j,case in enumerate(cases):
   if (root/'cases'/case['token']/'COMPLETE.json').exists():continue
   fold=case['fold']
   if fold not in banks:banks[fold]=Bank(a.K,fold)
   data=inputs.one(case['global_index']);z=torch.tensor(data['z'],device='cuda')[None];mask=torch.tensor(data['mask'],device='cuda');aux=torch.tensor(data['aux'],device='cuda')[None];mean=z[0,mask].mean(0).cpu().numpy();delta=banks[fold].shifts(mean,manifest['screening_dose']);plans=np.zeros((2*a.K+1,5,8,3),np.float32)
   baseline=read(IL/'predictions/TRAIN'/case['token']/'COMPLETE.json');saved=np.load(baseline['artifact']['path']);plans[0]=saved['trajectories']
   with torch.no_grad():
    native=sample_chain(model,z,aux,case['token'],noise=0)[1];assert np.max(abs(native.cpu().numpy()-plans[0,0]))<2e-4
    for k in range(1,len(delta)):
     edited=z+mask[None,:,None].float()*torch.tensor(delta[k],device='cuda')[None,None]
     for n in range(5):plans[k,n]=sample_chain(model,edited,aux,case['token'],noise=n)[1].cpu().numpy()
   job=dict(case=case,records=[dict(arm=str(k),noise=n,trajectory=plans[k,n]) for k in range(1,len(delta)) for n in range(5)]);pending.append(writer.submit(commit,case,plans,delta,scorer.submit(score,job)))
   if len(pending)>=2:pending.pop(0).result()
   if j%5==0:atomic(root/f'workers/rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(cases),seconds=time.monotonic()-begin))
  for f in pending:f.result()
 atomic(root/f'workers/rank{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_IL_OOF_LIBRARY_RANK',time=stamp(),scenes=len(cases),K=a.K),True)
 if a.scope=='DSW':atomic(BASE/'DSW_GATE.json',dict(status='PASS_B13_IL_OOF_OPERATOR_DSW',time=stamp(),K=a.K,scenes=len(cases),full_five_noise_true_feedback=True,IL_prefix_and_head=True),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;root=BASE/f'K{a.K}'/a.scope/f'pools/{a.pool:02d}';root.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  rank=a.pool*64+j;log=(root/f'rank{rank:03d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--K',str(a.K),'--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,rank))
 errors=[]
 for p,log,j in children:
  rc=p.wait();log.close()
  if rc:errors.append(dict(rank=j,returncode=rc))
 assert not errors,errors
 atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_IL_OOF_LIBRARY_POOL',time=stamp(),K=a.K,pool=a.pool,scope=a.scope),True)
def gate():
 check_code();manifest=read(BASE/'CASES.json')
 for case in manifest['cases'][:64]:assert read(BASE/'K8/real16/cases'/case['token']/'COMPLETE.json')['K']==8
 atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_IL_OOF_LIBRARY_REAL16',time=stamp(),scenes=64,operators=16,noise_count=5),True)
def canonical_permutation(K,fold):
 import numpy as np
 from scipy.optimize import linear_sum_assignment
 d=pickle.loads(Path(read(fitfolder(K,fold)/'COMPLETE.json')['artifact']['path']).read_bytes());centers=np.asarray(d['cluster']['centers'],np.float64);anchors=np.random.default_rng(2026111326+K).normal(size=(K,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True);rows,cols=linear_sum_assignment(-(anchors@centers.T));assert np.array_equal(rows,np.arange(K));return cols.tolist()
def select(a):
 check_code();import numpy as np,itertools
 manifest=read(BASE/'CASES.json');cases=manifest['cases'];permutations={fold:canonical_permutation(a.K,fold) for fold in [-1,0,1,2,3,4]}
 def one(case):
  d=read(BASE/f'K{a.K}/formal/cases'/case['token']/'COMPLETE.json')
  with np.load(d['arrays']['path']) as z:r=z['marginal'].mean(1)
  p=permutations[case['fold']];columns=[0]+[1+j for j in p]+[1+a.K+j for j in p];return r[columns]
 with concurrent.futures.ThreadPoolExecutor(32) as pool:r=np.stack(list(pool.map(one,cases)))
 weights=np.array([manifest['failure_population_weight']/manifest['failures'] if c['is_S0_failure'] else (1.-manifest['failure_population_weight'])/manifest['normal_reference'] for c in cases]);assert abs(weights.sum()-1)<1e-10;best=None;values=[]
 for bits in itertools.product([0,1],repeat=a.K):
  slots=[0]+[1+k+bits[k]*a.K for k in range(a.K)];v=float(r[:,slots].max(1)@weights);values.append(v)
  if best is None or v>best[0]:best=(v,list(bits),slots)
 full=permutations[-1];actual=[0]+[1+full[k]+best[1][k]*a.K for k in range(a.K)];artifact=npz(BASE/f'K{a.K}/OOF_CANONICAL_RESPONSE_MATRIX.npz',indices=np.array([c['global_index'] for c in cases]),conditional_marginal_mean5=r,weights=weights)
 atomic(BASE/f'K{a.K}/BANK_SELECTION_CANONICAL.json',dict(status='FROZEN_B13_IL_OOF_OPERATOR_LIBRARY_CANONICAL',time=stamp(),K=a.K,families=['mlp' if b else 'centroid_D0' for b in best[1]],slots=actual,canonical_slots=best[2],full_canonical_to_original_cluster=full,permutations={str(k):v for k,v in permutations.items()},cluster_labels='each fit independently Hungarian-matched to fixed data-independent random anchors; no full-fit teacher used to name heldout clusters',weighted_conditional_opportunity=best[0],configuration_count=len(values),screening_dose=1.5,native_alpha=2.,native_cap_D0=2.,strength_menu=[1.,1.5,2.],full_fit=ref(fitfolder(a.K,-1)/'COMPLETE.json'),matrix=artifact,only_TRAIN_OOF_selection=True,normal_population_weight=1.-manifest['failure_population_weight'],original_manifest_normal_weight_corrected=manifest['normal_population_weight']!=1.-manifest['failure_population_weight'],not_joint_policy_Oracle=True,not_an_ordinary_policy_result=True),True);print('IL_OOF_CANONICAL_BANK_FROZEN',a.K,best[:2],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','select']);p.add_argument('--K',type=int,default=8);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=512);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'select':lambda:select(a)}[a.action]()
