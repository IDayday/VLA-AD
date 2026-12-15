"""Original RL three-noise screen; zero flips and nonzero below90 get priority."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,pickle,lzma,dataclasses
BASE=ROOT/'stage5_synthetic_rl/critical_screen_v1'
FIELDS=['score','no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','comfort','driving_direction_compliance']

def score_init():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('SYN_critical_score/'+str(os.getpid()))

def score(job):
 import numpy as np
 from b13_syn_rl_input import metric
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorerConfig
 from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
 from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
 sys.path.append(str(W/'1021-simscale_rl_baseline'));from observed_scoring import ObservedHorizonPDMScorer
 cache=pickle.loads(lzma.decompress(Path(metric(job['row'])).read_bytes()));sampling=TrajectorySampling(num_poses=40,interval_length=.1);simulator=PDMSimulator(sampling);scorer=ObservedHorizonPDMScorer(sampling,PDMScorerConfig(progress_weight=5.,ttc_weight=5.,comfortable_weight=2.));values=[]
 for plan in job['plans']:
  result=dataclasses.asdict(pdm_score(cache,Trajectory(np.asarray(plan,np.float32),TrajectorySampling(num_poses=8,interval_length=.5)),sampling,simulator,scorer));values.append([float(result[f]) for f in FIELDS])
 return np.asarray(values,np.float64)

def worker(a):
 environment(f'SYN_critical/{a.scope}/{a.rank}');check_code();import torch,numpy as np
 from b13_syn_rl_input import case_folder
 from b10_driver_teacher import load_head,sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;rows=read(ROOT/'stage5_synthetic_rl/resources/source_v2/DATA32.json')['TRAIN'];take=list(enumerate(rows));take=take[:1] if a.scope=='DSW' else take[:64] if a.scope=='real16' else take;take=take[a.rank::a.world];head=load_head().requires_grad_(False);start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as pool:
  for j,(i,row) in enumerate(take):
   folder=BASE/'cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]
   if (folder/'COMPLETE.json').exists():continue
   receipt=read(case_folder(row)/'COMPLETE.json');z=np.load(receipt['result']['path']);state=torch.tensor(z['z'][None],device='cuda');aux=torch.tensor(z['aux'][None],device='cuda')
   with torch.no_grad():
    if j==0:
     actual=sample_chain(head,state,aux,receipt['identity']['token'],noise=0)[1].cpu().numpy();assert np.max(abs(actual-z['base_plan']))<2e-4
    plans=np.stack([z['base_plan']]+[sample_chain(head,state,aux,receipt['identity']['token'],noise=n)[1].cpu().numpy() for n in [1,2]])
   values=pool.submit(score,dict(row=row,plans=plans)).result(timeout=1800);assert values.shape==(3,7) and np.isfinite(values).all() and ((values>=0)&(values<=1)).all();pdms=values[:,0]*100;flip=bool(np.any(pdms==0.) and np.any(pdms>0.));eligible=bool(pdms.mean()<90. and np.any(pdms>0.));artifact=npz(folder/'RESULTS.npz',trajectories=plans,components=values,PDMS=pdms);atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_ORIGINAL_RL_SYN_THREE_NOISE_SCREEN',time=stamp(),index=i,sample_id=row['sample_id'],PDMS=pdms.tolist(),zero_nonzero_flip=flip,eligible=eligible,tier=0 if flip else 1 if eligible else 2,all_three_zero=bool(np.all(pdms==0.)),result=artifact,noise_indices=[0,1,2],scoring='observed4s_5_5_2_not_official_real_PDMS',original_RL_frozen=True,S0_plan_reused_from_raw_validated_cache=True),True);atomic(BASE/f'{a.scope}/workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(take),seconds=time.monotonic()-start))
 atomic(BASE/f'{a.scope}/workers/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_SYN_CRITICAL_SCREEN_RANK',time=stamp(),scenes=len(take)),True)
 if a.scope=='DSW':atomic(BASE/'DSW_GATE.json',dict(status='PASS_B13_SYN_CRITICAL_THREE_NOISE_DSW',time=stamp(),S0_replayed=True,noise_indices=[0,1,2]),True)

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/f'{a.scope}/launches';folder.mkdir(parents=True,exist_ok=True);children=[]
 for rank in range(64):
  log=(folder/f'{rank:03d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world','64'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,rank))
 failures=[]
 for p,log,rank in children:
  code=p.wait();log.close()
  if code:failures.append(dict(rank=rank,returncode=code))
 assert not failures,failures;atomic(BASE/f'{a.scope}/COMPLETE.json',dict(status='COMPLETE_B13_SYN_THREE_NOISE_SCREEN_POOL',time=stamp(),scope=a.scope),True)

def gate():
 check_code();rows=read(ROOT/'stage5_synthetic_rl/resources/source_v2/DATA32.json')['TRAIN'][:64]
 for row in rows:
  d=read(BASE/'cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]/'COMPLETE.json');assert d['noise_indices']==[0,1,2] and d['original_RL_frozen'] and d['sample_id']==row['sample_id']
 atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_SYN_CRITICAL_THREE_NOISE_REAL16',time=stamp(),scenes=64,three_noises=True,not_training_seeds=True),True)

def select():
 check_code();import numpy as np
 source=ROOT/'stage5_synthetic_rl/resources/source_v2/DATA32.json';rows=read(source)['TRAIN'];scores=[];selected=[];flips=0;zeros=0
 for row in rows:
  d=read(BASE/'cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]/'COMPLETE.json');values=np.array(d['PDMS']);assert d['sample_id']==row['sample_id'];flip=bool((values==0).any() and (values>0).any());eligible=bool(values.mean()<90. and (values>0).any());assert flip==d['zero_nonzero_flip'] and eligible==d['eligible'];scores.append(values);flips+=int(flip);zeros+=int((values==0).all())
  if eligible:selected.append(dict(row,screen_tier=0 if flip else 1,screen_PDMS=values.tolist()))
 selected.sort(key=lambda r:(r['screen_tier'],hashlib.sha256(('critical-v1|'+r['sample_id']).encode()).hexdigest()));artifact=npz(BASE/'ALL_SCREEN_SCORES.npz',PDMS=np.array(scores));assert selected
 atomic(BASE/'SELECTION.json',dict(status='FROZEN_B13_SYNTHETIC_CRITICAL_TRAINING_POOL',time=stamp(),source=ref(source),screened=len(rows),selected=len(selected),zero_nonzero_flip=flips,other_nonzero_mean_below90=len(selected)-flips,all_three_zero_excluded=zeros,other_high_mean_excluded=len(rows)-len(selected)-zeros,rows=selected,criteria='S0S1S2 mean<90 and max>0; zero/nonzero flips tier0, other eligible tier1; include all eligible, no artificial domain balancing',noise_indices=[0,1,2],model='original RL E0',not_selection_by_TUNE_or_TEST=True,scoring='observed4s TTCvalidapprox3.1 5:5:2 proxy',scores=artifact),True);print('SYN_CRITICAL_POOL_SELECTED',len(selected),flips,zeros,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool','gate','select']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args();{'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'select':select}[a.action]()
