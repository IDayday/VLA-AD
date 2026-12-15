"""R1 paired versus cross-session shuffled endpoints; equal eight centroids and physical budgets."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage3_ablations/PAIRING_CONTROL'
def prepare():
 environment('S3_pairing_fit','v2');check_code();import numpy as np,pickle
 from b13_expert_fit import modules
 geo,_=modules();parent=W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/preparation/stage_a_final_factory_v1/ALLTRAIN_PLAN.json';plan=read(parent);pack=read(plan['pair_pack']['path']);wanted=set(plan['Q_indices']);records=[];f=[];s=[]
 for source in pack['cases']:
  d=read(source['path'])
  if d['index'] not in wanted:continue
  assert d['canonical_qualified_pair'];z=np.load(d['arrays']['path']);counts=z['token_counts_int64'].astype(np.float64);f.append((z['Base_pooled_float64']*counts[:,None]).sum(0)/counts.sum());s.append((z['teacher_pooled_float64']*counts[:,None]).sum(0)/counts.sum());records.append(dict(index=d['index'],token=d['token'],session=d['session']))
 assert len(records)==len(wanted)==1807;F=np.stack(f);S=np.stack(s);d=S-F;rms=np.sqrt((d*d).mean(1));D0=float(np.median(rms));sessions=np.array([r['session'] for r in records]);tokens=[r['token'] for r in records];payloads=[];rows=[]
 for variant in range(4):
  permutation=np.arange(len(F));rng=np.random.default_rng(2026111335+variant)
  if variant:
   groups=[np.flatnonzero(sessions==ss) for ss in sorted(set(sessions))];rng.shuffle(groups)
   for g in groups:rng.shuffle(g)
   order=np.concatenate(groups);maximum=max(map(len,groups));shift=int(rng.integers(maximum,len(F)-maximum+1));permutation[order]=np.roll(order,shift);assert (sessions!=sessions[permutation]).all() and len(set(permutation))==len(F)
  teacher=S[permutation];delta=teacher-F;current_rms=np.sqrt(np.square(delta).mean(1));space=geo.fit_space(F,teacher,current_rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE';B=space['basis'];g=geo.geometry(B,dict(view='valid_shared384'),np.full(len(F),.5,np.float64),delta,current_rms);cl=geo.cluster(g,'C_to_P',8,tokens,sessions.tolist(),'B13_R1_FIXED_CLUSTER_INITIALIZATION');shifts=[np.zeros(384,np.float32)]
  for k in range(8):
   dd=delta[cl['labels']==k]@B;dd/=np.maximum(np.linalg.norm(dd,axis=1,keepdims=True),1e-12);center=dd.mean(0);center/=max(float(np.linalg.norm(center)),1e-12);direction=center@B.T;shift=direction/np.linalg.norm(direction)*D0*np.sqrt(384.)*2.*1.5;shifts.append(shift.astype(np.float32))
  name='PAIRED' if variant==0 else f'SHUFFLE{variant-1}';shifts=np.stack(shifts);assert np.max(abs(np.sqrt(np.square(shifts[1:].astype(np.float64)).mean(1))-3*D0))<1e-6;payloads.append(dict(name=name,shifts=shifts,basis=B,cluster=cl,permutation=permutation,space=space));rows.append(dict(name=name,seed=2026111335+variant,paired=variant==0,cross_session_fraction=float((sessions!=sessions[permutation]).mean()),raw_difference_RMS_median=float(np.median(current_rms)),actual_candidate_RMS=3*D0,cluster_pairs=np.bincount(cl['labels'],minlength=8).tolist()))
 p=BASE/'BANKS.pkl';p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();p.write_bytes(pickle.dumps(payloads,protocol=pickle.HIGHEST_PROTOCOL));atomic(BASE/'READY.json',dict(status='READY_B13_PAIRED_SHUFFLED_EIGHT_CENTROID_CONTROLS',time=stamp(),banks=ref(p),source=ref(parent),pairs=1807,rows=rows,D0=D0,only_TRAIN_fit=True,paired_anchor_all_centroids_not_identical_to_main_mixed_operator_bank=True,normalization='each branch normalizes its own differences for SVD; all actual edits use same original paired D0',comparison='same endpoint marginals; three one-to-one cross-session shuffled assignments, same K/D48/centroid recipe and physical edit norm',indices=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json')['indices']),True)
def worker(a):
 environment(f'S3_pairing/{a.scope}/{a.rank}');check_code();import numpy as np,torch,pickle
 from b13_il_library import Inputs
 from b10_driver_teacher import load_head,sample_chain
 from b13_strength_collect import score_init,score,FIELDS
 proof=read(BASE/'READY.json');banks=pickle.loads(Path(proof['banks']['path']).read_bytes());variants=len(banks);meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');ordinary=read(W/'1028-drivor_trajectory_selection_batch8/manifests/ORDINARY.json')['rows'];ids=meta['indices']['TUNE']+meta['indices']['TEST'];ids=ids[:1] if a.scope=='DSW' else ids[:64] if a.scope=='real16' else ids;ids=ids[a.rank::a.world];torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;head=load_head().requires_grad_(False);inputs=Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');baseplans=np.load(W/'1028-drivor_trajectory_selection_batch8/cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r');basescores=np.load(W/'1028-drivor_trajectory_selection_batch8/analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');folder=BASE/a.scope;start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring,concurrent.futures.ThreadPoolExecutor(1) as writer:
  pending=[]
  def commit(i,plans,future,reused):
   values=future.result(timeout=3600);assert len(values)==(variants-(1 if reused is not None else 0))*40;scores=np.zeros((variants,9,5,7),np.float64);scores[:,0]=basescores[i,0][None]
   if reused is not None:scores[0]=reused
   for r in values:
    arm,k=map(int,r['arm'].split(':'));n=int(r['seed_index']);scores[arm,k,n]=[r['score'][f] for f in FIELDS]
   assert np.isfinite(scores).all();artifact=npz(folder/f'cases/{i:06d}/OUTPUTS.npz',components=scores,trajectories=plans);atomic(folder/f'cases/{i:06d}/COMPLETE.json',dict(status='COMPLETE_B13_PAIRING_CONTROL_CASE',time=stamp(),index=i,arrays=artifact,variant_names=[b['name'] for b in banks],same_physical_budget=True,Base_reused=True),True)
  for j,i in enumerate(ids):
   if (folder/f'cases/{i:06d}/COMPLETE.json').exists():continue
   values=inputs.one(i);z=torch.tensor(values['z'],device='cuda')[None];mask=torch.tensor(values['mask'],device='cuda');aux=torch.tensor(values['aux'],device='cuda')[None];plans=np.zeros((variants,9,5,8,3),np.float32);plans[:,0]=baseplans[i,0][None];reused=None;native_cache={}
   if getattr(a,'reuse_anchor',None):
    source=read(Path(a.reuse_anchor)/f'formal/cases/{i:06d}/COMPLETE.json');saved=np.load(source['arrays']['path']);plans[0]=saved['trajectories'][0];reused=saved['components'][0].copy()
   with torch.no_grad():
    for arm,b in enumerate(banks):
     if arm==0 and reused is not None:continue
     for k in range(1,9):
      key=b['shifts'][k].tobytes()
      if key in native_cache:plans[arm,k]=native_cache[key];continue
      edited=z+mask[None,:,None].float()*torch.tensor(b['shifts'][k],device='cuda')[None,None]
      for n in range(5):plans[arm,k,n]=sample_chain(head,edited,aux,ordinary[i]['token'],noise=n)[1].cpu().numpy()
      native_cache[key]=plans[arm,k].copy()
   row=ordinary[i];metric=row['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
   if metric.startswith(old):metric=str(W/metric[len(old):])
   job=dict(token=row['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=[dict(arm=f'{arm}:{k}',seed_index=n,trajectory=plans[arm,k,n].tolist()) for arm in range(variants) if reused is None or arm!=0 for k in range(1,9) for n in range(5)]);pending.append(writer.submit(commit,i,plans,scoring.submit(score,job),reused))
   if len(pending)>=2:pending.pop(0).result()
   if j%5==0:atomic(folder/f'workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(ids),seconds=time.monotonic()-start))
  for f in pending:f.result()
 atomic(folder/f'workers/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_PAIRING_CONTROL_RANK',time=stamp(),scenes=len(ids)),True)
 if a.scope=='DSW':atomic(BASE/'DSW_GATE.json',dict(status='PASS_B13_PAIRING_CONTROL_DSW',time=stamp(),variants=variants,candidates_per_variant=9,noises=5),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/a.scope/f'pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  r=a.pool*64+j;log=(folder/f'rank{r:03d}.log').open('x');command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(r),'--world',str(a.world),'--bank-root',str(BASE)]
  if getattr(a,'reuse_anchor',None):command+=['--reuse-anchor',a.reuse_anchor]
  p=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,r))
 errors=[]
 for child,log,r in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=r,returncode=rc))
 assert not errors,errors
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_PAIRING_CONTROL_POOL',time=stamp(),pool=a.pool,scope=a.scope),True)
def gate():
 check_code();import numpy as np
 m=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');ids=(m['indices']['TUNE']+m['indices']['TEST'])[:64];variants=len(read(BASE/'READY.json')['rows'])
 for i in ids:
  d=read(BASE/f'real16/cases/{i:06d}/COMPLETE.json');z=np.load(d['arrays']['path']);assert z['components'].shape==(variants,9,5,7) and np.isfinite(z['components']).all()
 atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_PAIRING_CONTROL_REAL16',time=stamp(),scenes=64,variants=variants,five_noises=True,inference_per_GPU=4),True)
def accept():
 check_code();import numpy as np
 m=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');rows=[];names=[r['name'] for r in read(BASE/'READY.json')['rows']]
 for pop in ['TUNE','TEST']:
  ids=m['indices'][pop];scores=np.stack([np.load(read(BASE/f'formal/cases/{i:06d}/COMPLETE.json')['arrays']['path'])['components'][...,0] for i in ids])*100
  for arm,name in enumerate(names):
   values=scores[:,arm].mean(2);base=values[:,0];best=values.max(1);rows.append(dict(population=pop,name=name,scenes=len(ids),Base_PDMS=float(base.mean()),Oracle_PDMS=float(best.mean()),Oracle_delta=float((best-base).mean()),forced_mean_expert_delta=float((values[:,1:].mean(1)-base).mean()),all_results_privileged_not_routing=True))
 atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_PAIRED_SHUFFLED_EQUAL_BUDGET_BEHAVIOR',time=stamp(),rows=rows,source=ref(BASE/'READY.json'),all_scenes_all_experts_all_noises=True,paired_anchor_is_same_centroid_only_recipe=True,not_ordinary_policy=True,does_not_close_all_unpaired_methods=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','accept']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=512);p.add_argument('--pool',type=int,default=0);p.add_argument('--bank-root');p.add_argument('--reuse-anchor');a=p.parse_args()
 if a.bank_root:BASE=Path(a.bank_root).resolve();assert BASE.is_relative_to(ROOT/'stage3_ablations')
 {'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'accept':accept}[a.action]()
