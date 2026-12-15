"""Separate reward alignment from real-domain transfer on existing final selected trajectories."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,dataclasses,lzma,pickle
S5=ROOT/'stage5_synthetic_rl';BASE=S5/'diagnosis/final_selected'
FIELDS=['score','no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','comfort','driving_direction_compliance']
def initialize():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('final_RL_reward_diagnosis/'+str(os.getpid()))
 global ShortScorer,SIM,SAMPLING,CONFIG
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer,PDMScorerConfig
 from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
 from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
 class FixedTTC31(PDMScorer):
  def _calculate_ttc(self):
   old=self.proposal_sampling
   try:self.proposal_sampling=TrajectorySampling(num_poses=31,interval_length=.1);return super()._calculate_ttc()
   finally:self.proposal_sampling=old
 ShortScorer=FixedTTC31;SAMPLING=TrajectorySampling(num_poses=40,interval_length=.1);SIM=PDMSimulator(SAMPLING);CONFIG=PDMScorerConfig(progress_weight=10.,ttc_weight=5.,comfortable_weight=2.)
def short_score(cache,plans):
 import numpy as np
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
 rows=[]
 for plan in plans:
  d=dataclasses.asdict(pdm_score(cache,Trajectory(np.asarray(plan,np.float32),TrajectorySampling(num_poses=8,interval_length=.5)),SAMPLING,SIM,ShortScorer(SAMPLING,CONFIG)));rows.append([float(d[k]) for k in FIELDS])
 result=np.array(rows);assert np.isfinite(result).all();return result
def gate():
 initialize();check_code();import numpy as np
 from b13_syn_rl_input import case_folder,metric,reward_group
 row=read(S5/'resources/source_v2/DATA32.json')['SYN_HELD'][0];z=np.load(read(case_folder(row)/'COMPLETE.json')['result']['path']);cache=pickle.loads(lzma.decompress(Path(metric(row)).read_bytes()));first=reward_group(dict(row=row,trajectories=[z['base_plan']]))[0];second=short_score(cache,[z['base_plan']])[0];error=max(abs(float(first[k])-second[j]) for j,k in enumerate(FIELDS));assert error<1e-10,error
 atomic(BASE/'REWARD_EQUIVALENCE_GATE.json',dict(status='PASS_B13_FIXED_TTC31_MATCHES_OBSERVED_SYN_REWARD',time=stamp(),maximum_component_error=error,actual_synthetic_case=row['sample_id'],no_training_or_base_change=True),True)
def initialize_real(source=None):
 initialize();import numpy as np
 from b13_rl_selected import arguments
 from b13_syn_base_eval import evaluation
 global REAL_DIR,REAL_OUT,ORIGINAL_PLANS,ORIGINAL_COMPONENTS,ORDINARY
 source_path=Path(source) if source else evaluation(arguments('TUNE'))/'formal/TUNE';REAL_DIR=source_path;REAL_OUT=BASE/('pilot_real' if source else 'real_TUNE');source=W/'1028-drivor_trajectory_selection_batch8';ORIGINAL_PLANS=np.load(source/'cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r');ORIGINAL_COMPONENTS=np.load(source/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');ORDINARY=read(source/'manifests/ORDINARY.json')['rows']
def real_case(i):
 import numpy as np
 from repair_score import cache_at
 folder=REAL_OUT/f'cases/{i:06d}'
 if (folder/'COMPLETE.json').exists():return
 p=read(REAL_DIR/f'cases/{i:06d}/COMPLETE.json');new=np.load(p['arrays']['path']);oldplans=ORIGINAL_PLANS[i,0];oldvalues=ORIGINAL_COMPONENTS[i,0];known=np.stack([oldvalues,new['components']]);plans=np.stack([oldplans,new['trajectories']]);path=ORDINARY[i]['metric_cache'];legacy='/mnt/sjc_workspace/ReCogDrive/'
 if path.startswith(legacy):path=str(W/path[len(legacy):])
 cache=cache_at(path,sha(path));short=short_score(cache,plans.reshape(-1,8,3)).reshape(2,5,7);other=[1,2,4,5,6];error=float(np.max(abs(short[:,:,other]-known[:,:,other])));assert error<1e-10,(i,error);native_reward=known[:,:,1]*known[:,:,2]*(10*known[:,:,4]+5*known[:,:,3]+2*known[:,:,5])/17;result=npz(folder/'OBJECTIVES.npz',benchmark=known[:,:,0],native_GRPO=native_reward,observed_SYN_like=short[:,:,0],short_components=short);atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_SAME_REAL_CASE_THREE_OBJECTIVES',time=stamp(),index=i,result=result,non_TTC_components_unchanged_max_error=error,no_new_trajectory_generation=True),True)
def real_pool(a):
 check_code();ids=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json')['indices']['TUNE'];ids=ids[:4] if a.scope=='DSW' else ids;start=time.monotonic();done=0
 with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize_real) as pool:
  for _ in pool.map(real_case,ids,chunksize=4):done+=1;atomic(BASE/f'real_TUNE/{a.scope}/LIVE.json',dict(time=stamp(),done=done,total=len(ids),seconds=time.monotonic()-start))
 atomic(BASE/f'real_TUNE/{a.scope}/COMPLETE.json',dict(status='COMPLETE_B13_SELECTED_RL_THREE_OBJECTIVE_REAL_TUNE',time=stamp(),scenes=len(ids)),True)
def pilot_real():
 initialize_real(S5/'evaluation/segment00/formal/TUNE');check_code();ids=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json')['indices']['TUNE'][:4]
 for i in ids:real_case(i)
 atomic(BASE/'REAL_DSW_GATE.json',dict(status='PASS_B13_THREE_OBJECTIVE_REAL_CASES_DSW',time=stamp(),scenes=4,pilot_actual_checkpoint_only_for_engineering=True,final_selection_not_changed=True,non_TTC_components_replayed=True),True)
def syn_worker(a):
 environment('final_RL_SYN_HELD/'+str(a.rank));check_code();import numpy as np,torch
 from b13_syn_rl_input import case_folder,reward_group
 from b10_driver_teacher import load_head,sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;selection=read(S5/'LONG_BASE_SELECTION.json');manifest=read(selection['best_non_E0']['model']['path']);head=load_head().requires_grad_(False);head.load_state_dict(torch.load(manifest['actor']['path'],map_location='cuda',weights_only=False)['head']);take=read(S5/'resources/source_v2/DATA32.json')['SYN_HELD'];take=take[:1] if a.scope=='DSW' else take[:64] if a.scope=='real16' else take;take=take[a.rank::a.world]
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as scorer:
  for j,row in enumerate(take):
   dest=BASE/'SYN_HELD/cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]
   if (dest/'COMPLETE.json').exists():continue
   receipt=read(case_folder(row)/'COMPLETE.json');z=np.load(receipt['result']['path'])
   with torch.no_grad():plan=sample_chain(head,torch.tensor(z['z'][None],device='cuda'),torch.tensor(z['aux'][None],device='cuda'),receipt['identity']['token'])[1].cpu().numpy()
   result=scorer.submit(reward_group,dict(row=row,trajectories=[z['base_plan'],plan])).result(timeout=1200);atomic(dest/'COMPLETE.json',dict(status='COMPLETE_B13_SELECTED_RL_SYN_HELD_REWARD',time=stamp(),sample_id=row['sample_id'],original=result[0],continued=result[1],model=selection['best_non_E0']['model'],noise='S0',not_standard_real_PDMS=True),True);atomic(BASE/f'SYN_HELD/workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(take)))
 atomic(BASE/f'SYN_HELD/workers/{a.scope}/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_SELECTED_RL_SYN_HELD_RANK',time=stamp(),scenes=len(take)),True)
def syn_pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/'SYN_HELD/launches'/a.scope;folder.mkdir(parents=True,exist_ok=True);children=[]
 for r in range(64):
  log=(folder/f'{r:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'syn_worker','--rank',str(r),'--world','64','--scope',a.scope],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[r%16]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,r))
 errors=[]
 for child,log,r in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=r,returncode=rc))
 assert not errors,errors;atomic(BASE/f'SYN_HELD/{a.scope}/COMPLETE.json',dict(status='COMPLETE_B13_SELECTED_RL_SYN_HELD_POOL',time=stamp(),scope=a.scope),True)
def accept():
 check_code();import numpy as np
 ids=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json')['indices']['TUNE'];keys=['benchmark','native_GRPO','observed_SYN_like'];matrix=[]
 for i in ids:
  d=read(BASE/f'real_TUNE/cases/{i:06d}/COMPLETE.json');z=np.load(d['result']['path']);matrix.append(np.stack([z[k] for k in keys],1))
 matrix=np.stack(matrix)*100;assert matrix.shape==(17475,2,3,5);rows=[dict(objective=key,original=float(matrix[:,0,j].mean()),continued=float(matrix[:,1,j].mean()),delta=float((matrix[:,1,j]-matrix[:,0,j]).mean()),same_real_cases_and_trajectories=True) for j,key in enumerate(keys)];s=[]
 for row in read(S5/'resources/source_v2/DATA32.json')['SYN_HELD']:
  d=read(BASE/'SYN_HELD/cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]/'COMPLETE.json');s.append([d['original']['score']*100,d['continued']['score']*100])
 s=np.array(s);artifact=npz(BASE/'RESULTS.npz',real_indices=np.array(ids),real_objectives=matrix,source_held_synthetic=s);atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_SELECTED_RL_OBJECTIVE_AND_DOMAIN_DIAGNOSIS',time=stamp(),selected=ref(S5/'LONG_BASE_SELECTION.json'),full_real_TUNE=rows,synthetic_source_held_scenes=len(s),synthetic_observed4s_S0=dict(original=float(s[:,0].mean()),continued=float(s[:,1].mean()),delta=float((s[:,1]-s[:,0]).mean())),results=artifact,no_training_configuration_added=True,not_a_reward_causal_intervention=True,interpretation='same-real-case objectives separate weights and TTC-support measurement effects; synthetic-vs-real remains domain/observation difference, not proof all data bias removed'),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['gate','pilot_real','real_pool','syn_worker','syn_pool','accept']);p.add_argument('--scope',default='formal');p.add_argument('--workers',type=int,default=80);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args();globals()[a.action](a) if a.action in ['real_pool','syn_worker','syn_pool'] else globals()[a.action]()
