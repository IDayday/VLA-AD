"""Fresh raw-image synthetic inputs; old unmatched hidden caches are never consumed."""
from b13_common import *
import pickle,lzma,dataclasses
BASE=ROOT/'stage5_synthetic_rl';SIM=W/'1021-simscale_rl_baseline'
def case_folder(row):return BASE/'cache/raw_v2/cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]
def raw_features(row):
 from navsim.common.dataclasses import AgentInput,SensorConfig
 from model.recogdrive_features import ReCogDriveFeatureBuilder
 frames=pickle.loads(Path(row['raw_path']).read_bytes());assert len(frames)>=12
 frames=[dict(f,lidar_path=f.get('lidar_path') or '') for f in frames];sensors=SensorConfig(cam_f0=[3],cam_l0=[],cam_l1=[],cam_l2=[],cam_r0=[],cam_r1=[],cam_r2=[],cam_b0=[],lidar_pc=[]);inp=AgentInput.from_scene_dict_list(frames[:4],Path(row['sensor_root']),4,sensors)
 return ReCogDriveFeatureBuilder(cache_hidden_state=False).compute_features(inp),frames
class RawEncoder:
 def __init__(self):
  import torch
  from transformers import AutoModel
  original=AutoModel.from_pretrained
  def eager(*args,**kwargs):kwargs['use_flash_attn']=False;return original(*args,**kwargs)
  AutoModel.from_pretrained=eager
  try:
   from model.recogdrive_backbone import RecogDriveBackbone
   self.config=read(B1/'configs/repair_final_baseline.json');self.backbone=RecogDriveBackbone('internvl',self.config['vlm'],'cuda').eval().requires_grad_(False)
  finally:AutoModel.from_pretrained=original
  from b10_driver_teacher import load_head
  self.head=load_head().requires_grad_(False);self.original_lm_head=self.backbone.model.language_model.lm_head.forward;self.backbone.model.language_model.lm_head.forward=lambda x:x
 def encode(self,row,pack=None,strict=False):
  import torch,numpy as np
  from vlm_core import prepare,question
  from b10_driver_teacher import sample_chain
  raw,frames=raw_features(row) if pack is None else pack;inputs,_=prepare(self.backbone,raw)
  with torch.no_grad():hidden=self.backbone.model(**inputs).hidden_states[-1].float();z=self.head.feature_encoder(hidden)
  aux=torch.cat([raw[k].reshape(-1) for k in ['history_trajectory','status_feature','high_command_one_hot']]).float().cuda()[None];assert aux.shape==(1,24) and z.shape[-1]==384;token=frames[3]['token']
  with torch.no_grad():states,plan=sample_chain(self.head,z,aux,token)
  assert torch.isfinite(z).all() and torch.isfinite(aux).all() and torch.isfinite(plan).all()
  parity=None
  if strict:
   self.backbone.model.language_model.lm_head.forward=self.original_lm_head
   with torch.no_grad():again=self.backbone(raw['pixel_values'].cuda(),[question(raw)],[len(raw['pixel_values'])]).hidden_states[-1].float()
   self.backbone.model.language_model.lm_head.forward=lambda x:x
   error=float((hidden-again).abs().max());assert error==0.,error
   from transformers.feature_extraction_utils import BatchFeature
   # Use the original planner get_action path directly, with identical seed.
   torch.manual_seed(seed(token));torch.cuda.manual_seed_all(seed(token))
   with torch.no_grad():native=self.head.get_action(hidden,BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20])),deterministic=False)['pred_traj']
   error_plan=float((native.reshape(8,3)-plan).abs().max());assert error_plan<2e-4,error_plan;parity=dict(raw_official_backbone_hidden_max_error=error,original_get_action_vs_cached_suffix_max_error=error_plan)
  values=dict(z=z[0].cpu().numpy(),aux=aux[0].cpu().numpy(),base_plan=plan.cpu().numpy(),mask=inputs['attention_mask'][0].bool().cpu().numpy())
  return values,dict(token=token,frames=len(frames),raw_source=ref(row['raw_path']),front_image=str(Path(row['sensor_root'])/frames[3]['cams']['CAM_F0']['data_path']),map_location=frames[3]['map_location'],parity=parity)
def metric(row):
 old=SIM/'cache/metrics_4s'/row['sample_id']/'complete.json'
 if old.exists():
  d=read(old);value=d['path'];legacy='/mnt/sjc_workspace/ReCogDrive/'
  if value.startswith(legacy):value=str(W/value[len(legacy):])
  if Path(value).is_file():assert sha(value)==d['sha256'];return value
 # Only the task-private directory may be created for a missing metric cache.
 out=case_folder(row)/'metric';complete=out/'COMPLETE.json'
 if complete.exists():return read(complete)['path']
 from navsim.common.dataclasses import Scene,SensorConfig
 from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
 sys.path.append(str(SIM));from observed_processor import MetricCacheProcessor
 frames=pickle.loads(Path(row['raw_path']).read_bytes());frames=[dict(f,lidar_path=f.get('lidar_path') or '') for f in frames[:12]];scene=Scene.from_scene_dict_list(frames,Path(row['sensor_root']),4,8,SensorConfig.build_no_sensors());scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],os.environ['NUPLAN_MAP_VERSION']);entry=MetricCacheProcessor(str(out),True).compute_metric_cache(scenario);atomic(complete,dict(path=entry.file_name,time=stamp()),True);return entry.file_name
def reward_group(job):
 if job['row'].get('domain')=='REAL_REPLAY':return real_reward_group(job)
 import numpy as np
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorerConfig
 from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
 sys.path.append(str(SIM));from observed_scoring import ObservedHorizonPDMScorer
 cache=pickle.loads(lzma.decompress(Path(metric(job['row'])).read_bytes()));sampling=TrajectorySampling(num_poses=40,interval_length=.1);simulator=PDMSimulator(sampling);cfg=PDMScorerConfig(progress_weight=10.,ttc_weight=5.,comfortable_weight=2.);scorer=ObservedHorizonPDMScorer(sampling,cfg);results=[]
 for plan in job['trajectories']:
  out=pdm_score(cache,Trajectory(np.asarray(plan,np.float32),TrajectorySampling(num_poses=8,interval_length=.5)),sampling,simulator,scorer);d={k:float(v) for k,v in dataclasses.asdict(out).items()};assert all(np.isfinite(v) for v in d.values());expected=d['no_at_fault_collisions']*d['drivable_area_compliance']*(10*d['ego_progress']+5*d['time_to_collision_within_bound']+2*d['comfort'])/17;assert abs(d['score']-expected)<1e-8;results.append(d)
 return results
def real_reward_group(job):
 """Full observed real horizon, preserving original GRPO 10:5:2 reward weights."""
 import numpy as np
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer,PDMScorerConfig
 from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
 from repair_score import cache_at
 row=job['row'];path=row['metric_cache'];legacy='/mnt/sjc_workspace/ReCogDrive/'
 if path.startswith(legacy):path=str(W/path[len(legacy):])
 cfg=read(B1/'configs/repair_final_baseline.json')['scoring'];sampling=TrajectorySampling(**cfg['proposal_sampling']);cache=cache_at(path,sha(path));scoring=dict(cfg['scorer'],progress_weight=10.,ttc_weight=5.,comfortable_weight=2.);results=[]
 for plan in job['trajectories']:
  out=pdm_score(cache,Trajectory(np.asarray(plan,np.float32),TrajectorySampling(num_poses=8,interval_length=.5)),sampling,PDMSimulator(sampling),PDMScorer(sampling,PDMScorerConfig(**scoring)));d={k:float(v) for k,v in dataclasses.asdict(out).items()};assert all(np.isfinite(v) for v in d.values());expected=d['no_at_fault_collisions']*d['drivable_area_compliance']*(10*d['ego_progress']+5*d['time_to_collision_within_bound']+2*d['comfort'])/17;assert abs(d['score']-expected)<1e-8;results.append(d)
 return results
