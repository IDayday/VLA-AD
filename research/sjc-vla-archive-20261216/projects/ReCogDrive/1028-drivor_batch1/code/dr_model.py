"""Official frozen forward, with an accepted encoded-prefix reuse entry point."""
from dr_common import *
def load():
 import torch
 from omegaconf import OmegaConf
 from navsim.agents.drivoR.drivor_model import DrivoRModel
 cfg=OmegaConf.load(DR/'navsim/planning/script/config/common/agent/drivoR.yaml').config
 cfg.image_backbone.model_weights=str(DR/'weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors')
 cfg.lidar_backbone.model_weights=cfg.image_backbone.model_weights
 ck=torch.load(OFFICIAL,map_location='cpu',weights_only=False);state=ck['state_dict'];prefix='agent._drivor_model.';assert all(k.startswith(prefix) for k in state)
 model=DrivoRModel(cfg);out=model.load_state_dict({k[len(prefix):]:v for k,v in state.items()},strict=True);assert not out.missing_keys and not out.unexpected_keys
 model=model.eval().requires_grad_(False).cuda();audit=dict(checkpoint=ref(OFFICIAL),keys=len(state),epoch=ck['epoch'],global_step=ck['global_step'],config=OmegaConf.to_container(cfg,resolve=True),source=ref(DR/'navsim/agents/drivoR/drivor_model.py'))
 return model,cfg,audit
def encoded(model,ego,scene):
 import torch
 tokens=ego+model.init_feature.weight[None];refined=model.trajectory_decoder(tokens,scene)
 plans=model.traj_head[model._config.ref_num](refined[-1]).reshape(len(ego),64,8,3)
 tokens=model.scorer_attention(model.pos_embed(plans.reshape(len(ego),64,-1)),scene)+ego
 logits=model.scorer(plans,tokens)[0]
 keys=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','driving_direction_compliance','comfort'];cfg=model._config
 proxy=cfg.noc*logits[keys[0]].sigmoid().log()+cfg.dac*logits[keys[1]].sigmoid().log()+cfg.ddc*logits[keys[4]].sigmoid().log()+(cfg.ttc*logits[keys[2]].sigmoid()+cfg.ep*logits[keys[3]].sigmoid()+cfg.comfort*logits[keys[5]].sigmoid()).log()
 return plans,proxy,torch.stack([logits[k] for k in keys],-1)
def fresh_features(i,cfg):
 import pickle
 from navsim.common.dataclasses import AgentInput,SensorConfig
 from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder
 row=read(B8/'manifests/ORDINARY.json')['rows'][i]
 with Path(row['raw_path']).open('rb') as f:frames=pickle.load(f)
 n=int(row['frame_index']);assert frames[n]['token']==row['token']
 sensors=SensorConfig(**{k:list(cfg[k]) for k in ['cam_f0','cam_b0','cam_l0','cam_l1','cam_l2','cam_r0','cam_r1','cam_r2','lidar_pc']})
 inp=AgentInput.from_scene_dict_list(frames[n-3:n+1],Path(row['sensor_root']),4,sensors)
 return DrivoRFeatureBuilder(cfg).compute_features(inp)
