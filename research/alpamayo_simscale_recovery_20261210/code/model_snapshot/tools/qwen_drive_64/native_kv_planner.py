"""Observed-input deployment of the direct64 native-KV motion expert."""
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from navsim.agents.qwen_drive_64.dense_visual import DenseVisualQwenDrive64Heads
from navsim.agents.qwen_drive_64.model import ModelConfig, QwenDrive64Heads
from navsim.agents.qwen_drive_64.native_kv_mot import NativeKVDirect64, config_for_backbone
from navsim.agents.qwen_drive_64.native_kv_scorer import NativeKVScorer, SCHEMA as SCORER_SCHEMA
from tools.qwen_drive_64.native_kv_features import NativeKVFeatureEncoder


class NativeKVPlanner:
    def __init__(self, path, device, checkpoint_data=None):
        self.device = torch.device(device)
        saved = checkpoint_data or torch.load(Path(path), map_location='cpu', weights_only=False)
        if saved['schema'] not in ('direct64_native_kv_mot_inference_v1', SCORER_SCHEMA):
            raise ValueError('Expected a direct64 native-KV checkpoint')
        recipe = saved['recipe']
        heads = QwenDrive64Heads(ModelConfig(**saved['model_config']), saved['model']['base.heads.anchors'])
        base = DenseVisualQwenDrive64Heads(heads, recipe['dense_branch_init'],
                    recipe['scorer_visual_reading'], recipe['generator_visual_fusion'])
        config = config_for_backbone(recipe['backbone_family'])
        self.model = (NativeKVScorer(base, config, recipe['native_scorer_mode'])
                      if saved['schema'] == SCORER_SCHEMA else NativeKVDirect64(base, config))
        self.model.load_state_dict(saved['model'], strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.encoder = NativeKVFeatureEncoder(recipe['backbone_family'], self.device)

    @torch.inference_mode()
    def predict_observed(self, rows):
        batch = self.encoder.batch(rows)
        with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model(batch)
