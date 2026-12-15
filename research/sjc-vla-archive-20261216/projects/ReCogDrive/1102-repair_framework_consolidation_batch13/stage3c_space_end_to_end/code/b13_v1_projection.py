"""R3 full1807 paired-state compression, session-held bases and actual five-noise v1 behaviour."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage3_ablations/TEACHER_COMPRESSION';ARMS=['FULL_TEACHER','MEAN_BROADCAST','P32','P32_norm','P48','P48_norm','P64','P64_norm']
def endpoints(case):
 import numpy as np
 source=read(case['source']['path']);members=source['source_members'];assert len(members)==2;arrays=[]
 for item in members:
  z=np.load(item['archive']['path']);a=np.array(z[item['member']]);assert a.dtype==np.float32 and a.shape==(2800,384);assert hashlib.sha256(a.tobytes()).hexdigest()==item['array_sha256'];arrays.append(a)
 return arrays
def prepare():
 environment('v1_projection_prepare','v2');check_code();import numpy as np
 from b13_expert_fit import modules
 geo,_=modules();parent=read(ROOT/'stage3_ablations/PAIRING_CONTROL/READY.json')['source'];plan=read(parent['path']);pack=read(plan['pair_pack']['path']);take=set(plan['Q_indices']);rows=[];f=[];s=[];rms=[]
 for source in pack['cases']:
  d=read(source['path'])
  if d['index'] not in take:continue
  z=np.load(d['arrays']['path']);counts=z['token_counts_int64'].astype(np.float64);f.append((z['Base_pooled_float64']*counts[:,None]).sum(0)/counts.sum());s.append((z['teacher_pooled_float64']*counts[:,None]).sum(0)/counts.sum());rms.append(float(z['actual_fulltoken_teacher_RMS_float64']));rows.append(dict(index=d['index'],token=d['token'],session=d['session'],moments=d['arrays'],archive=d['source_members'][0]['archive'],source=source,Base_S0=float(z['canonical_Base_S0_score_float64'])*100,teacher_S0=float(z['canonical_teacher_S0_score_float64'])*100))
 assert len(rows)==1807;sessions=sorted(set(r['session'] for r in rows));np.random.default_rng(20261113).shuffle(sessions);folds={s:i%5 for i,s in enumerate(sessions)};which=np.array([folds[r['session']] for r in rows]);F=np.stack(f);S=np.stack(s);rms=np.array(rms,np.float64);spaces=[];provenance=[]
 original=read(Path(plan['output_root'])/'SPACES/D/RESULT.json');old=np.load(original['decoder']['path'])['basis_float64'];full=geo.fit_space(F,S,rms,'D','valid_shared384',48);error=float(np.max(abs(full['basis']@full['basis'].T-old@old.T)));assert error<1e-8,error;assert abs(float(np.median(rms))-original['D0'])<1e-12
 for k in range(5):
  fit=np.flatnonzero(which!=k);held=np.flatnonzero(which==k);space=geo.fit_space(F[fit],S[fit],rms[fit],'D','valid_shared384',64);assert space['status']=='VALID_SPACE';spaces.append(space['basis']);provenance.append(dict(fold=k,fit_pairs=len(fit),held_pairs=len(held),fit_sessions=sorted(set(rows[i]['session'] for i in fit)),held_sessions=sorted(set(rows[i]['session'] for i in held))))
 artifact=npz(BASE/'SPACES.npz',basis=np.stack(spaces),fold=which,mean_delta=S-F);atomic(BASE/'CASES.json',dict(status='READY_B13_V1_FULL_PAIRED_TEACHER_COMPRESSION',time=stamp(),scenes=len(rows),rows=rows,spaces=artifact,folds=provenance,arms=ARMS,source=parent,all_TRAIN=True,session_held_bases=True,main_full_fit_projector_error=error,main_D0_reproduced=True,per_scene_teacher_is_privileged=True),True)
def worker(a):
 environment(f'v1_projection/{a.scope}/{a.rank}');check_code();import numpy as np,torch
 from b13_il_library import Inputs
 from b10_driver_teacher import load_head,sample_chain
 from b13_strength_collect import score,score_init,FIELDS
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;head=load_head().requires_grad_(False);inputs=Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');m=read(BASE/'CASES.json');sp=np.load(m['spaces']['path']);ids=np.arange(len(m['rows']));ids=ids[:1] if a.scope=='DSW' else ids[:64] if a.scope=='real16' else ids;ids=ids[a.rank::a.world];ordinary=read(W/'1028-drivor_trajectory_selection_batch8/manifests/ORDINARY.json')['rows'];known=np.load(W/'1028-drivor_trajectory_selection_batch8/cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r');folder=BASE/a.scope
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer:
  for j,p in enumerate(ids):
   case=m['rows'][int(p)];out=folder/'cases'/case['token']
   if (out/'COMPLETE.json').exists():continue
   i=case['index'];base,teacher=endpoints(case);values=inputs.one(i);assert np.array_equal(base,values['z']);mask=torch.tensor(values['mask'],device='cuda');assert np.array_equal(base[~values['mask']],teacher[~values['mask']]);z=torch.tensor(base,device='cuda')[None];full=torch.tensor(teacher,device='cuda')[None];aux=torch.tensor(values['aux'],device='cuda')[None];d=sp['mean_delta'][p];B=sp['basis'][sp['fold'][p]];plans=np.zeros((9,5,8,3),np.float32);norms=[];conditions=[full,z+mask[None,:,None].float()*torch.tensor(d,device='cuda',dtype=torch.float32)[None,None]]
   for dim in [32,48,64]:
    projected=(d@B[:,:dim])@B[:,:dim].T
    for match in [False,True]:
     delta=projected.copy()
     if match:delta*=np.linalg.norm(d)/max(float(np.linalg.norm(delta)),1e-20)
     conditions.append(z+mask[None,:,None].float()*torch.tensor(delta,device='cuda',dtype=torch.float32)[None,None]);norms.append(dict(arm=f'P{dim}'+('_norm' if match else ''),retained_mean_delta_norm=float(np.linalg.norm(delta)/np.linalg.norm(d))))
   with torch.no_grad():
    for n in range(5):
     plans[0,n]=sample_chain(head,z,aux,case['token'],noise=n)[1].cpu().numpy();assert np.max(abs(plans[0,n]-known[i,0,n]))<2e-4
    for k,condition in enumerate(conditions,1):
     for n in range(5):plans[k,n]=sample_chain(head,condition,aux,case['token'],noise=n)[1].cpu().numpy()
   row=ordinary[i];metric=row['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
   if metric.startswith(old):metric=str(W/metric[len(old):])
   job=dict(token=case['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=[dict(arm='Base' if k==0 else ARMS[k-1],seed_index=n,trajectory=plans[k,n].tolist()) for k in range(9) for n in range(5)]);result=scorer.submit(score,job).result(timeout=1800);components=np.array([[r['score'][f] for f in FIELDS] for r in result]).reshape(9,5,7);assert abs(components[0,0,0]*100-case['Base_S0'])<1e-8;assert abs(components[1,0,0]*100-case['teacher_S0'])<1e-8,(case['token'],components[1,0,0]*100,case['teacher_S0']);artifact=npz(out/'OUTPUTS.npz',trajectories=plans,components=components);atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_V1_HELD_TEACHER_COMPRESSION_CASE',time=stamp(),index=i,token=case['token'],fold=int(sp['fold'][p]),arrays=artifact,norms=norms,full_teacher_S0_replayed=True,ordinary_prefix_exact=True,privileged=True),True);atomic(folder/f'workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(ids)))
 marker=folder/f'workers/{a.rank:03d}/COMPLETE.json'
 if not marker.exists():atomic(marker,dict(status='COMPLETE_B13_V1_TEACHER_COMPRESSION_RANK',time=stamp(),scenes=len(ids)),True)
 if a.scope=='DSW':atomic(BASE/'DSW_GATE.json',dict(status='PASS_B13_V1_TEACHER_COMPRESSION_DSW',time=stamp(),full_teacher_and_Base_replayed=True,five_noises=True),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/a.scope/f'pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 logs=folder/'attempts'/os.environ.get('RECOG_POOL_TASK','manual');logs.mkdir(parents=True,exist_ok=False)
 for j in range(64):
  r=a.pool*64+j;log=(logs/f'rank{r:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(r),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,r))
 errors=[]
 for child,log,r in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=r,returncode=rc))
 assert not errors,errors
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_V1_TEACHER_COMPRESSION_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)
def gate():
 check_code();import numpy as np
 m=read(BASE/'CASES.json')
 for c in m['rows'][:64]:
  d=read(BASE/'real16/cases'/c['token']/'COMPLETE.json');z=np.load(d['arrays']['path']);assert z['components'].shape==(9,5,7) and all(np.isfinite(z[k]).all() for k in z.files)
 atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_V1_TEACHER_COMPRESSION_REAL16',time=stamp(),scenes=64,arms=ARMS,actual_teacher_and_Base_replayed=True),True)
def accept():
 check_code();import numpy as np
 m=read(BASE/'CASES.json');mat=np.stack([np.load(read(BASE/'formal/cases'/c['token']/'COMPLETE.json')['arrays']['path'])['components'][...,0] for c in m['rows']])*100;base=mat[:,0].mean(1);teacher=mat[:,1].mean(1);rows=[]
 for k,arm in enumerate(ARMS,1):
  values=mat[:,k].mean(1);rows.append(dict(arm=arm,scenes=len(base),Base_PDMS=float(base.mean()),PDMS=float(values.mean()),gain=float((values-base).mean()),retained_full_teacher_gain=float((values-base).sum()/(teacher-base).sum()),per_noise_PDMS=mat[:,k].mean(0).tolist(),positive_gain_fraction=float((values>base).mean())))
 artifact=npz(BASE/'RESULTS.npz',indices=np.array([c['index'] for c in m['rows']]),per_noise_PDMS=mat);atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_V1_ALL1807_SESSION_HELD_TEACHER_COMPRESSION',time=stamp(),rows=rows,result=artifact,all_bases_exclude_evaluated_session=True,fixed_state_selection_on_S0=True,qualification_population='1807TRAIN same-scene S0-high GT-optimized endpoints',all_results_privileged_not_ordinary=True,not_a_new_fitted_expert_bank=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','accept']);p.add_argument('--scope',default='formal');p.add_argument('--pool',type=int,default=0);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=256);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'accept':accept}[a.action]()
