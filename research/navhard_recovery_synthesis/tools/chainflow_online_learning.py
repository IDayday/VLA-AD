"""Online image-conditioned ChainFlow adaptation using its native HF path.

The public VLM builder is called afresh inside every forward. Its historical
name mentions caching, but no feature cache is read or written here. The native
CPU transfer of hidden states is differentiable and intentionally retained for
initial numerical qualification. This is a new recovery fine-tuning protocol.
"""
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'repos/ChainFlow-VLA'
sys.path.insert(0, str(REPO / 'nuplan-devkit'))
sys.path.insert(0, str(REPO))
os.environ.setdefault('HF_MODULES_CACHE', str(ROOT / 'cache/hf_modules_vla'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn
from navsim.agents.chainflow_vla.chainflow_vla_model import ChainFlowVLAModel
from navsim.agents.chainflow_vla.builders.feature_builder import ChainFlowVLAFeatureBuilder
from navsim.agents.chainflow_vla.losses.loss import ChainFlowVLALoss
from navsim.agents.internvl_agent import InternVLHFBackbone, InternVLHiddenStateFeatureBuilder
from navsim.common.dataclasses import AgentInput, SensorConfig


TRAIN_ROLES = ('vlm_projector', 'dino_adapter', 'ego', 'ar', 'dit')


def parameter_role(name):
    if name.startswith('vlm.model.mlp1.'):
        return 'vlm_projector'
    if name.startswith('planner.score_decoder.'):
        return 'scorer'
    if name.startswith('planner.trajectory_decoder.diffusion_decoder.'):
        return 'dit'
    if name.startswith('planner.trajectory_decoder.'):
        return 'ar'
    if name.startswith('planner.hist_encoding.'):
        return 'ego'
    if name == 'planner.scene_embeds' or name.startswith('planner.image_backbone.neck.'):
        return 'dino_adapter'
    if name.startswith('planner.image_backbone.model.') and any(
            s in name for s in ['.linear_a_q.', '.linear_b_q.', '.linear_a_v.', '.linear_b_v.']):
        return 'dino_adapter'
    return 'foundation_frozen'


class OnlineChainFlow(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        release = OmegaConf.load(REPO / 'navsim/planning/script/config/common/agent/chainflow_vla_stage2.yaml')
        self.config = release.config
        self.config.image_backbone.model_weights = str(ROOT / 'checkpoints/dinov2/model.safetensors')
        self.planner = ChainFlowVLAModel(self.config)
        raw = torch.load(ROOT / 'checkpoints/chainflow/stage2_navtrainval_9485.ckpt',
                         map_location='cpu', weights_only=False)['state_dict']
        prefix = '_chainflow_vla_model.'
        assert all(k.startswith(prefix) for k in raw)
        self.planner.load_state_dict({k[len(prefix):]: v for k, v in raw.items()}, strict=True)
        del raw
        self.planner.to(device)
        self.vlm = InternVLHFBackbone('internvl', str(ROOT / 'checkpoints/chainflow/vlm_2b'), device=device)
        self.front_builder = InternVLHiddenStateFeatureBuilder(
            cache_hidden_state=True, cache_mode=False, max_dynamic_patch=12,
            dynamic_image_size=True, use_thumbnail=True, force_image_size=448)
        self.front_builder.backbone = self.vlm
        self.image_builder = ChainFlowVLAFeatureBuilder(self.config)
        self.sensors = SensorConfig(**{k: list(self.config[k]) for k in
            ['cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0', 'lidar_pc']})
        self.criterion = ChainFlowVLALoss(**{k: v for k, v in release.loss.items() if k != '_target_'})
        self.eval()

    def observation(self, row):
        assert row['research_split'] == 'train'
        with Path(row['metadata_path']).open('rb') as f:
            frames = pickle.load(f)
        observation = self.history_observation(frames[:4], Path(row['sensor_root']), row)
        teacher = np.load(row['teacher_path'])['teacher']
        assert teacher.shape == (8, 3) and np.isfinite(teacher).all()
        observation['teacher'] = torch.tensor(teacher, dtype=torch.float32)[None]
        return observation

    def history_observation(self, history, sensor_root, row):
        """Build causal features independently of future supervision/teachers."""
        assert len(history) == 4 and row['research_split'] == 'train'
        def agent_input(items, paths=False):
            return AgentInput.from_scene_dict_list(items, sensor_root, 4, self.sensors, load_image_path=paths)
        features = self.image_builder.compute_features(agent_input(history))
        poison = self.image_builder.compute_features(agent_input(history + [{'forbidden_future': True}] * 8))
        assert all(torch.equal(v, poison[k]) for k, v in features.items())
        assert features['image'].shape == (4, 3, 672, 1148)
        assert features['ego_status'].shape == (4, 11)
        assert all(torch.isfinite(v).all() for v in features.values())
        return {'features': features, 'vlm_input': agent_input(history, paths=True), 'row': row}

    def image_features(self, obs, pixel_grad=False):
        device = next(self.planner.parameters()).device
        features = {k: v.unsqueeze(0).to(device) for k, v in obs['features'].items()}
        features['image'].requires_grad_(pixel_grad)
        # Same parent seed for real/shifted states. Never omit scenario_token:
        # the public DDIM path otherwise uses secrets-based random noise.
        features['scenario_token'] = [obs['row']['noise_token']]
        return features

    def online_hidden(self, obs):
        # Native prompt, patch ordering, 2800-token padding and all hidden tokens.
        native = self.front_builder.compute_features(obs['vlm_input'])
        hidden = native['last_hidden_state'][None].to(next(self.planner.parameters()).device)
        assert hidden.shape[-1] == 1536 and torch.isfinite(hidden).all()
        return hidden

    def forward(self, obs, targets=None, pixel_grad=False):
        features = self.image_features(obs, pixel_grad=pixel_grad)
        hidden = self.online_hidden(obs)
        if hidden.requires_grad:
            hidden.retain_grad()
        features['vlm_hidden_state'] = hidden
        return self.planner(features, targets), features

    def configure_recovery_training(self):
        counts = {}
        for name, parameter in self.named_parameters():
            role = parameter_role(name)
            parameter.requires_grad_(role in TRAIN_ROLES)
            counts[role] = counts.get(role, 0) + parameter.numel()
        assert all(counts.get(role, 0) > 0 for role in (*TRAIN_ROLES, 'scorer', 'foundation_frozen'))
        self.config.train_scorer = False
        self.planner._train_scorer = False
        self.planner.trajectory_decoder.diffusion_decoder.detach_vlm_context = False
        self.train()
        # eval() keeps deterministic frozen foundation layers; it does not
        # disable autograd through the LLM to the trainable visual projector.
        self.vlm.eval()
        self.planner.image_backbone.model.eval()
        self.planner.score_decoder.eval()
        return counts

    def load_trainable_state(self, state):
        parameters = dict(self.named_parameters())
        expected = {n for n, p in parameters.items() if p.requires_grad}
        assert set(state) == expected
        with torch.no_grad():
            for name, value in state.items():
                assert value.shape == parameters[name].shape
                parameters[name].copy_(value)
