"""Own-Base OOF centroid/MLP selection and full real feedback for synthetic-RL repair."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,pickle,itertools
S6=ROOT/'stage6_repair_after_synthetic_rl';BASE=S6/'library';K=8
def sources():
 import b13_il_library as lib
 lib.FIT=S6/'expert_fitting';return lib
def head():
 import torch
 from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
 source=read(S6/'base/COMPLETE.json')['weights'];saved=torch.load(source['path'],map_location='cpu',weights_only=False);m=ReCogDriveDiffusionPlanner(saved['config']);m.load_state_dict(saved['state'],strict=True);return m.cuda().float().eval().requires_grad_(False)
def prepare():
 check_code();import numpy as np
 from b13_rl_selected import arguments
 from b13_syn_base_eval import evaluation
 meta=read(NV/'resources/DATA.json');cases=[None]*115434
 for pop in ['TRAIN','TUNE','TEST']:
  folder=evaluation(arguments(pop))/f'formal/{pop}'
  for i in meta['indices'][pop]:cases[i]=dict(meta['rows'][i],population=pop,base_case=str(folder/f'cases/{i:06d}/COMPLETE.json'))
 fit=pickle.loads(Path(read(S6/'expert_fitting/fold0/COMPLETE.json')['artifact']['path']).read_bytes());folds=fit['folds'];rows=[]
 for i in meta['indices']['TRAIN']:
  c=cases[i];d=read(c['base_case']);score=float(np.load(d['arrays']['path'])['components'][0,0]*100);c['baseline_PDMS_S0']=score;c['fold']=int(folds.get(c['session'],int(hashlib.sha256(c['session'].encode()).hexdigest()[:8],16)%5));c['is_S0_failure']=score<70;rows.append(c)
 failed=[c for c in rows if c['is_S0_failure']];normal=sorted([c for c in rows if not c['is_S0_failure']],key=lambda c:hashlib.sha256(('b13-newRL-normal|'+c['token']).encode()).hexdigest())[:8192];teacher=read(W/'1101-repair_selection_integration_batch11/stage4/teacher32/COMPLETE.json');teacherids=np.load(teacher['result']['path'])['indices'].tolist();atomic(BASE/'CASES.json',dict(status='READY_B13_NEW_BASE_LIBRARY_FEEDBACK',time=stamp(),cases=cases,OOF_cases=failed+normal,failures=len(failed),normal_reference=len(normal),failure_population_weight=len(failed)/85813,teacher32=teacherids,lambda_fixed=1.5,K=8,source_model=ref(S6/'base/COMPLETE.json'),own_pairs_only=True,template=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json')),True)
def worker(a):
 environment(f'newBase_library/{a.scope}/{a.rank}');check_code();import numpy as np,torch
 from b10_driver_teacher import sample_chain
 from b13_strength_collect import score,score_init,FIELDS
 lib=sources();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;model=head();inputs=lib.Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');m=read(BASE/'CASES.json');oof=a.scope in ['OOF','DSW_OOF','real16OOF'];cases=m['OOF_cases'] if oof else m['cases'];cases=cases[:1] if a.scope.startswith('DSW') else cases[:64] if a.scope.startswith('real16') else cases;cases=cases[a.rank::a.world];banks={};selection=read(BASE/'BANK_SELECTION.json') if not oof else None;slots=selection['slots'] if selection else None;teacher=set(m['teacher32']);folder=BASE/a.scope;ordinary=read(W/'1028-drivor_trajectory_selection_batch8/manifests/ORDINARY.json')['rows'];start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring,concurrent.futures.ThreadPoolExecutor(1) as writer:
  pending=[]
  def commit(c,plans,delta,endpoint,base_components,future):
   feedback=future.result(timeout=3600);count=plans.shape[0];assert len(feedback)==(count-1)*5;components=np.zeros((count,5,7),np.float64);components[0]=base_components
   for j,r in enumerate(feedback):k=1+j//5;n=j%5;components[k,n]=[r['score'][f] for f in FIELDS]
   arrays=dict(components=components,trajectories=plans,delta=delta,marginal=(components[...,0]-components[0:1,:,0])*100)
   if endpoint is not None:arrays['teacher_final']=endpoint
   artifact=npz(folder/'cases'/c['token']/'OUTPUTS.npz',**arrays);atomic(folder/'cases'/c['token']/'COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_LIBRARY_CASE',time=stamp(),index=c['global_index'],fold=c.get('fold',-1),arrays=artifact,OOF=oof,source_model=ref(S6/'base/COMPLETE.json'),old_experts_used=False,lambda_fixed=1.5),True)
  for j,c in enumerate(cases):
   if (folder/'cases'/c['token']/'COMPLETE.json').exists():continue
   i=c['global_index'];fold=c['fold'] if oof else -1
   if fold not in banks:banks[fold]=lib.Bank(8,fold)
   values=inputs.one(i);z=torch.tensor(values['z'],device='cuda')[None];mask=torch.tensor(values['mask'],device='cuda');aux=torch.tensor(values['aux'],device='cuda')[None];mean=z[0,mask].mean(0).cpu().numpy();delta=banks[fold].shifts(mean,1.5);delta=delta if oof else delta[slots];count=len(delta);baseline=np.load(read(c['base_case'])['arrays']['path']);plans=np.zeros((count,5,8,3),np.float32);plans[0]=baseline['trajectories'];base_components=baseline['components'].copy();endpoint=np.zeros((count,8,3),np.float32) if not oof and i in teacher else None
   with torch.no_grad():
    states,plan=sample_chain(model,z,aux,c['token'],noise=0);assert np.max(abs(plan.cpu().numpy()-plans[0,0]))<2e-4
    if endpoint is not None:endpoint[0]=states[2].cpu().numpy()
    for k in range(1,count):
     edited=z+mask[None,:,None].float()*torch.tensor(delta[k],device='cuda')[None,None]
     for n in range(5):
      states,plan=sample_chain(model,edited,aux,c['token'],noise=n);plans[k,n]=plan.cpu().numpy()
      if n==0 and endpoint is not None:endpoint[k]=states[2].cpu().numpy()
   row=ordinary[i];metric=row['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
   if metric.startswith(old):metric=str(W/metric[len(old):])
   job=dict(token=c['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=[dict(arm=str(k),seed_index=n,trajectory=plans[k,n].tolist()) for k in range(1,count) for n in range(5)]);pending.append(writer.submit(commit,c,plans,delta,endpoint,base_components,scoring.submit(score,job)))
   if len(pending)>=2:pending.pop(0).result()
   if j%5==0:atomic(folder/f'workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(cases),seconds=time.monotonic()-start))
  for f in pending:f.result()
 atomic(folder/f'workers/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_LIBRARY_RANK',time=stamp(),scenes=len(cases),scope=a.scope),True)
 if a.scope.startswith('DSW'):atomic(BASE/f'{a.scope}_GATE.json',dict(status='PASS_B13_NEW_BASE_LIBRARY_SINGLE',time=stamp(),scope=a.scope,five_noises=True),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/a.scope/f'pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  r=a.pool*64+j;log=(folder/f'rank{r:03d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(r),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,r))
 errors=[]
 for child,log,r in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=r,returncode=rc))
 assert not errors,errors
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_LIBRARY_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)
def gate(a):
 check_code();import numpy as np
 m=read(BASE/'CASES.json');cases=(m['OOF_cases'] if a.scope=='real16OOF' else m['cases'])[:64];count=17 if a.scope=='real16OOF' else 9
 for c in cases:
  z=np.load(read(BASE/a.scope/'cases'/c['token']/'COMPLETE.json')['arrays']['path']);assert z['components'].shape==(count,5,7) and z['delta'].shape==(count,384) and all(np.isfinite(z[k]).all() for k in z.files);assert np.array_equal(z['delta'][0],np.zeros(384,np.float32))
 atomic(BASE/f'{a.scope}_GATE.json',dict(status='PASS_B13_NEW_BASE_LIBRARY_REAL16',time=stamp(),scope=a.scope,scenes=64),True)
def select():
 check_code();import numpy as np
 lib=sources();m=read(BASE/'CASES.json');cases=m['OOF_cases'];permutations={f:lib.canonical_permutation(8,f) for f in [-1,0,1,2,3,4]};values=[]
 for c in cases:
  z=np.load(read(BASE/'OOF/cases'/c['token']/'COMPLETE.json')['arrays']['path']);p=permutations[c['fold']];values.append(z['marginal'].mean(1)[[0]+[1+j for j in p]+[9+j for j in p]])
 r=np.stack(values);weights=np.array([m['failure_population_weight']/m['failures'] if c['is_S0_failure'] else (1-m['failure_population_weight'])/m['normal_reference'] for c in cases]);assert abs(weights.sum()-1)<1e-10;best=None
 for bits in itertools.product([0,1],repeat=8):
  columns=[0]+[1+j+8*bits[j] for j in range(8)];value=float(r[:,columns].max(1)@weights)
  if best is None or value>best[0]:best=(value,list(bits))
 slots=[0]+[1+permutations[-1][j]+8*best[1][j] for j in range(8)];artifact=npz(BASE/'OOF_RESPONSE_MATRIX.npz',indices=np.array([c['global_index'] for c in cases]),marginal=r,weights=weights);atomic(BASE/'BANK_SELECTION.json',dict(status='FROZEN_B13_NEW_BASE_OPERATOR_BANK',time=stamp(),K=8,lambda_fixed=1.5,slots=slots,families=['mlp' if b else 'centroid_D0' for b in best[1]],TRAIN_OOF_Oracle_gain=best[0],permutations={str(k):v for k,v in permutations.items()},responses=artifact,uses_TUNE_or_TEST=False,source_model=ref(S6/'base/COMPLETE.json'),template=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json')),True)
def merge():
 check_code();import numpy as np
 m=read(BASE/'CASES.json');folder=BASE/'merged/v1';folder.mkdir(parents=True,exist_ok=False);d=np.lib.format.open_memmap(folder/'DELTA.npy',mode='w+',dtype=np.float32,shape=(115434,9,384));p=np.lib.format.open_memmap(folder/'TRAJECTORIES.npy',mode='w+',dtype=np.float32,shape=(115434,9,5,8,3));c=np.lib.format.open_memmap(folder/'COMPONENTS.npy',mode='w+',dtype=np.float64,shape=(115434,9,5,7));ids=np.array(m['teacher32']);where={int(i):j for j,i in enumerate(ids)};targets=np.zeros((32768,9,8,3),np.float32)
 for case in m['cases']:
  i=case['global_index'];z=np.load(read(BASE/'full/cases'/case['token']/'COMPLETE.json')['arrays']['path']);d[i]=z['delta'];p[i]=z['trajectories'];c[i]=z['components']
  if i in where:targets[where[i]]=z['teacher_final']
 d.flush();p.flush();c.flush();teacher=npz(folder/'TEACHER32.npz',indices=ids,final_states=targets);rows=[]
 for pop in ['TRAIN','TUNE','TEST']:
  ii=np.array(read(NV/'resources/DATA.json')['indices'][pop]);values=np.array(c[ii,...,0].mean(2))*100;rows.append(dict(population=pop,Base_PDMS=float(values[:,0].mean()),Oracle_PDMS=float(values.max(1).mean()),scenes=len(ii)))
 atomic(BASE/'merged/COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_FULL_REPAIR_BEHAVIOR',time=stamp(),scenes=115434,K=8,lambda_fixed=1.5,teacher_final=teacher,delta_path=str(folder/'DELTA.npy'),trajectory_path=str(folder/'TRAJECTORIES.npy'),components_path=str(folder/'COMPONENTS.npy'),rows=rows,source_model=ref(S6/'base/COMPLETE.json'),not_an_ordinary_result=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','select','merge']);p.add_argument('--scope',default='OOF');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=256);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':lambda:gate(a),'select':select,'merge':merge}[a.action]()
