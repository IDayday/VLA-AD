"""The shared native-feature inference path for static and closed-loop tests."""
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from navsim.agents.qwen_drive_64.model import ModelConfig,QwenDrive64Heads
from tools.qwen_drive_64.prefix import FEATURE_SPEC,DEFAULT_CHECKPOINT,FrozenDrivingPrefix
from tools.qwen_drive_64.training_data import INPUT_KEYS


class FrozenPlanner:
    def __init__(self,checkpoint,device='cuda'):
        self.path=Path(checkpoint).resolve();self.device=torch.device(device);self.prefix=None
        self.checkpoint=torch.load(self.path,map_location='cpu',weights_only=False);c=self.checkpoint
        self.backbone_family=c.get('recipe',{}).get('backbone_family','qwen_drive')
        if self.backbone_family=='alpamayo2_edge':
            from tools.qwen_drive_64.alpamayo_prefix import FEATURE_SPEC as ALPA_SPEC, DEFAULT_CHECKPOINT as ALPA_CHECKPOINT
            self.feature_spec,self.backbone_checkpoint=ALPA_SPEC,str(ALPA_CHECKPOINT)
        else:
            self.feature_spec,self.backbone_checkpoint=FEATURE_SPEC,str(DEFAULT_CHECKPOINT)
        self.requires_fine=c['schema']=='qwendrive64_fine_visual_scorer_inference_v1'
        self.requires_zero_inflated=c['schema']=='qwendrive64_zero_inflated_scorer_inference_v1'
        self.requires_nominal_road=c['schema']=='qwendrive64_nominal_pose_road_scorer_inference_v1'
        self.requires_distributional=c['schema']=='qwendrive64_distributional_scorer_inference_v1'
        self.requires_causal_plan=c['schema']=='qwendrive64_causal_plan_scorer_inference_v1'
        self.requires_generator_feature=c['schema']=='qwendrive64_generator_feature_scorer_inference_v1'
        self.causal_history=None
        self.requires_v2_supervision=c['schema'] in ('qwendrive64_v2_supervised_scorer_inference_v1',
                                                  'qwendrive64_causal_plan_scorer_inference_v1')
        self.fine_store=None;self.fine_encoder=None
        self.requires_history = bool(c.get('recipe',{}).get('history_visual_fusion',False))
        self.requires_calibration = c.get('recipe', {}).get('scorer_visual_reading') in (
            'candidate_corridor_blocks', 'global_then_candidate_corridor_blocks',
            'global_soft_candidate_corridor_bias') or c.get('recipe', {}).get('observed_ray_geometry') == 'actual' or c.get('recipe',{}).get('waypoint_visual_geometry_mode') is not None
        self.calibration_store = None
        self.supplementary_calibration_store = None
        if self.requires_calibration:
            from tools.qwen_drive_64.candidate_visual_cache import CalibrationStore
            self.calibration_store = CalibrationStore(c['recipe']['camera_calibrations'])
        self.requires_raw_observations = c['schema'] in (
            'qwendrive64_joint_last4_body_inference_v1', 'qwendrive64_joint_language_body_inference_v2',
            'qwendrive64_dense_joint_language_body_inference_v1', 'direct64_native_kv_mot_inference_v1',
            'direct64_native_kv_scorer_inference_v1')
        if self.requires_raw_observations:
            if c['schema'] in ('direct64_native_kv_mot_inference_v1', 'direct64_native_kv_scorer_inference_v1'):
                from tools.qwen_drive_64.native_kv_planner import NativeKVPlanner
                self.body_planner = NativeKVPlanner(self.path, self.device, checkpoint_data=c)
            elif c['schema'] == 'qwendrive64_dense_joint_language_body_inference_v1':
                from tools.qwen_drive_64.dense_joint_body_model import DenseJointBodyPlanner
                self.body_planner = DenseJointBodyPlanner(self.path, self.device, checkpoint_data=c)
            else:
                from tools.qwen_drive_64.joint_body_model import JointBodyPlanner
                self.body_planner = JointBodyPlanner(self.path, self.device, checkpoint_data=c)
            self.model = self.body_planner.model
            self.requires_dense = False
            return
        self.requires_dense = (c['schema'] == 'qwendrive64_dense_visual_inference_v1' or self.requires_fine
                               or self.requires_zero_inflated or self.requires_nominal_road or self.requires_distributional
                               or self.requires_v2_supervision or self.requires_generator_feature)
        if c['schema'] not in ('qwendrive64_inference_v1', 'qwendrive64_dense_visual_inference_v1', 'qwendrive64_waypoint_scorer_inference_v1', 'qwendrive64_kinematic_scorer_inference_v1','qwendrive64_fine_visual_scorer_inference_v1','qwendrive64_zero_inflated_scorer_inference_v1','qwendrive64_nominal_pose_road_scorer_inference_v1','qwendrive64_distributional_scorer_inference_v1','qwendrive64_v2_supervised_scorer_inference_v1','qwendrive64_causal_plan_scorer_inference_v1','qwendrive64_generator_feature_scorer_inference_v1') or c['feature_spec']!=self.feature_spec or c['backbone_checkpoint']!=self.backbone_checkpoint:raise ValueError('inference checkpoint/prefix contract differs')
        if c['selection']!=('imitation' if c['phase']=='generator' else 'scorer'):raise ValueError('checkpoint phase/selector contract differs')
        if c['schema'] == 'qwendrive64_kinematic_scorer_inference_v1':
            from navsim.agents.qwen_drive_64.kinematic_scorer import KinematicScorerQwenDrive64Heads
            heads = QwenDrive64Heads(ModelConfig(**c['model_config']), c['model']['heads.anchors'])
            self.model = KinematicScorerQwenDrive64Heads(heads)
        elif c['schema'] == 'qwendrive64_waypoint_scorer_inference_v1':
            from navsim.agents.qwen_drive_64.waypoint_scorer import WaypointScorerQwenDrive64Heads
            heads = QwenDrive64Heads(ModelConfig(**c['model_config']), c['model']['heads.anchors'])
            self.model = WaypointScorerQwenDrive64Heads(heads)
        elif self.requires_dense:
            from navsim.agents.qwen_drive_64.dense_visual import DenseVisualQwenDrive64Heads
            wrapped = (self.requires_fine or self.requires_zero_inflated or self.requires_nominal_road
                       or self.requires_distributional or self.requires_v2_supervision or self.requires_generator_feature)
            anchor_key = 'base.heads.anchors' if wrapped else 'heads.anchors'
            if (self.requires_v2_supervision and not self.requires_causal_plan
                    and c.get('recipe',{}).get('v2_generator_feature_mode')):
                anchor_key = 'base.'+anchor_key
            heads = QwenDrive64Heads(ModelConfig(**c['model_config']), c['model'][anchor_key])
            self.model = DenseVisualQwenDrive64Heads(heads, c.get('recipe', {}).get('dense_branch_init', 'zero_gate_random_cross'),
                                                      c.get('recipe', {}).get('scorer_visual_reading', 'global'),
                                                      c.get('recipe', {}).get('generator_visual_fusion', False),
                                                      c.get('recipe', {}).get('scorer_candidate_relation_top_k', 0),
                                                      self.requires_history,
                                                      c.get('recipe', {}).get('observed_ray_geometry'),
                                                      c.get('recipe', {}).get('scorer_current_agent_queries', 0),
                                                      c.get('recipe', {}).get('current_agent_stop_memory_gradient', False),
                                                      c.get('recipe', {}).get('scorer_waypoint_visual_mode'),
                                                      c.get('recipe', {}).get('waypoint_visual_geometry_mode'))
            if self.requires_fine:
                from navsim.agents.qwen_drive_64.fine_visual import FineVisualPlannerHeads
                self.model=FineVisualPlannerHeads(self.model,c['recipe']['fine_use_information'],
                                                  c['recipe'].get('fine_fusion_mode','residual_cross_ff'))
            elif self.requires_zero_inflated:
                from navsim.agents.qwen_drive_64.zero_inflated_scorer import ZeroInflatedScorerHeads
                self.model=ZeroInflatedScorerHeads(self.model,c['recipe']['initial_nonzero_probability'])
            elif self.requires_nominal_road:
                from navsim.agents.qwen_drive_64.nominal_pose_road_scorer import NominalPoseRoadScorerHeads
                self.model=NominalPoseRoadScorerHeads(self.model)
            elif self.requires_distributional:
                from navsim.agents.qwen_drive_64.distributional_scorer import DistributionalScorerHeads
                self.model=DistributionalScorerHeads(
                    self.model,c['recipe']['distribution_bins'],c['recipe']['distribution_prior_sigma'])
            elif self.requires_generator_feature:
                from navsim.agents.qwen_drive_64.generator_feature_scorer import GeneratorFeatureScorer
                self.model=GeneratorFeatureScorer(self.model,c['recipe']['generator_feature_mode'])
            elif self.requires_v2_supervision:
                if self.requires_causal_plan:
                    from navsim.agents.qwen_drive_64.causal_plan_scorer import CausalPlanScorerHeads
                    self.model=CausalPlanScorerHeads(self.model,c['recipe']['previous_information'])
                else:
                    from navsim.agents.qwen_drive_64.v2_supervised_scorer import V2SupervisedScorerHeads
                    if c['recipe'].get('v2_generator_feature_mode'):
                        from navsim.agents.qwen_drive_64.generator_feature_scorer import GeneratorFeatureScorer
                        self.model=GeneratorFeatureScorer(self.model,c['recipe']['v2_generator_feature_mode'])
                    self.model=V2SupervisedScorerHeads(self.model,c['recipe']['v2_selector'])
        else:
            self.model=QwenDrive64Heads(ModelConfig(**c['model_config']),c['model']['anchors'])
        self.model.load_state_dict(c['model'],strict=True);self.model.to(self.device).eval().requires_grad_(False)
        torch.backends.cuda.matmul.allow_tf32=False

    def fine_feature(self,token,row=None):
        if not self.checkpoint['recipe']['fine_use_information']:
            return torch.zeros((1152,384),dtype=torch.bfloat16)
        if self.fine_store is None:
            from tools.qwen_drive_64.fine_scorer_features import FineFeatureStore
            self.fine_store=FineFeatureStore(self.checkpoint['recipe']['fine_visual_features'])
        if self.fine_store.available(token):return self.fine_store.batch([token],'cpu')['fine_visual_prefix'][0]
        if row is None:raise KeyError('frozenfinevisual observation unavailable: '+token)
        if self.fine_encoder is None:
            from tools.qwen_drive_64.fine_scorer_features import FrozenDinoCurrent
            self.fine_encoder=FrozenDinoCurrent(self.device)
        return self.fine_encoder(row)

    def observed_camera_calibration(self, token):
        if self.calibration_store.available(token):
            return self.calibration_store.get(token)
        extra = self.checkpoint['recipe'].get('camera_calibrations_navhard')
        if extra and self.supplementary_calibration_store is None:
            from tools.qwen_drive_64.candidate_visual_cache import CalibrationStore
            self.supplementary_calibration_store = CalibrationStore(extra)
        if self.supplementary_calibration_store is not None and self.supplementary_calibration_store.available(token):
            return self.supplementary_calibration_store.get(token)
        raise KeyError('current observation has no camera calibration: ' + token)

    @torch.inference_mode()
    def predict_features(self,features):
        if self.requires_raw_observations:
            raise ValueError('adapted VLM inference requires observed images or a native observed cut')
        for item in features:
            if item['feature_spec']!=self.feature_spec or item['backbone_checkpoint']!=self.backbone_checkpoint:raise ValueError('feature generation contract mismatch')
        batch={key:torch.stack([f[key] for f in features]).to(self.device) for key in INPUT_KEYS}
        if self.requires_causal_plan:
            from navsim.agents.qwen_drive_64.causal_plan_scorer import PREVIOUS_INPUT_KEYS
            batch.update({key:torch.stack([f[key] for f in features]).to(self.device)
                          for key in PREVIOUS_INPUT_KEYS})
        if self.requires_dense:
            batch['dense_prefix'] = torch.stack([f['dense_prefix'] for f in features]).to(self.device)
        if self.requires_fine:
            batch['fine_visual_prefix']=torch.stack([f['fine_visual_prefix'] for f in features]).to(self.device)
        if self.requires_history:
            for key in ('history_prefix','history_motion'):
                batch[key] = torch.stack([feature[key] for feature in features]).to(self.device)
        if self.requires_calibration:
            batch['camera_calibrations'] = [item['camera_calibration'] for item in features]
        if self.device.type=='cpu':batch['prefix']=batch['prefix'].float()
        # Match the trained head's math attention without changing how the
        # driving prefix was originally computed/cached.
        with sdpa_kernel(SDPBackend.MATH),torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
            output=self.model(batch,selection=self.checkpoint['selection'])
        return {key:value.float().cpu().numpy() if value.is_floating_point() else value.cpu().numpy() for key,value in output.items() if isinstance(value,torch.Tensor)}

    @torch.inference_mode()
    def predict_observed(self, rows):
        if not self.requires_raw_observations:
            raise ValueError('this observed-input entry point is for an adapted VLM')
        observed = [{key: row[key] for key in
                     ('token', 'images', 'ego_statuses', 'source_history_timestamps') if key in row}
                    for row in rows]
        output = self.body_planner.predict_observed(observed)
        return {key: value.float().cpu().numpy() if value.is_floating_point() else value.cpu().numpy()
                for key, value in output.items() if isinstance(value, torch.Tensor)}

    def infer(self,row):
        if self.requires_raw_observations:
            trajectory = self.predict_observed([row])['trajectory'][0]
            if trajectory.shape != (8, 3) or not np.isfinite(trajectory).all():
                raise ValueError('adapted VLM produced an invalid executed trajectory')
            return trajectory
        if self.prefix is None:
            if self.requires_dense:
                from tools.qwen_drive_64.dense_visual_prefix import dense_prefix_for_recipe
                self.prefix = dense_prefix_for_recipe(self.checkpoint['recipe'], self.device)
            elif self.backbone_family=='alpamayo2_edge':
                from tools.qwen_drive_64.alpamayo_prefix import FrozenAlpamayoPrefix
                self.prefix=FrozenAlpamayoPrefix(checkpoint=self.backbone_checkpoint,device=self.device)
            else:
                self.prefix=FrozenDrivingPrefix(device=self.device)
        feature = self.prefix(row)
        if self.requires_causal_plan:
            from tools.qwen_drive_64.causal_plan_state import previous_inputs
            feature.update(previous_inputs(row,self.causal_history))
        if self.requires_fine and 'fine_visual_prefix' not in feature:
            feature['fine_visual_prefix']=self.fine_feature(row['token'],row)
        if self.requires_calibration:
            feature['camera_calibration'] = (row['camera_calibration'] if 'camera_calibration' in row
                                              else self.observed_camera_calibration(row['token']))
        output=self.predict_features([feature])
        trajectory=output['trajectory'][0]
        if trajectory.shape!=(8,3) or not np.isfinite(trajectory).all():raise ValueError('model produced an invalid executed trajectory')
        if self.requires_causal_plan:
            from tools.qwen_drive_64.causal_plan_state import committed_plan
            self.causal_history=committed_plan(row,trajectory)
        return trajectory
