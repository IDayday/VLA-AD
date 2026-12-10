"""Live language LoRA with the existing direct64 visual G/S heads."""
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from navsim.agents.qwen_drive_64.dense_visual import DenseVisualQwenDrive64Heads
from navsim.agents.qwen_drive_64.model import ModelConfig
from tools.qwen_drive_64.joint_body_model import (
    DrivingLast4, JointBodyCheckpointView, language_attention_context,
)
from tools.qwen_drive_64.joint_heads import JointQwenDrive64Heads
from tools.qwen_drive_64.prefix import DEFAULT_CHECKPOINT, FEATURE_SPEC
from tools.qwen_drive_64.trainable_prefix import GradientSceneAdapter
from tools.qwen_drive_64.training_data import INPUT_KEYS
from tools.qwen_drive_64.vision_tower_features import pool_visual_tokens


SCHEMA = 'qwendrive64_dense_joint_language_body_inference_v1'


def dense_from_language_input(packet, image_token_id, merge_size):
    """The native layer0 image slots contain the frozen visual merger output."""
    if packet['cut_layer'] != 0 or len(packet['image_grid_thw']) != 12:
        raise ValueError('dense body inputs require the original12-image layer0 packet')
    image_slots = packet['input_ids'][0] == image_token_id
    tokens = packet['hidden_input'][0, image_slots].detach()
    return pool_visual_tokens(tokens, packet['image_grid_thw'], merge_size, (3, 7, 11))


class DenseJointBodyQwen64(nn.Module):
    def __init__(self, model_config, anchors, recipe, device):
        super().__init__()
        heads = JointQwenDrive64Heads(ModelConfig(**model_config), anchors).to(device)
        for name in ('generator_scene', 'scorer_scene'):
            previous = getattr(heads, name)
            adapter = GradientSceneAdapter(heads.config).to(device)
            adapter.load_state_dict(previous.state_dict(), strict=True)
            setattr(heads, name, adapter)
        if (recipe.get('scorer_visual_reading', 'global') != 'global'
                or recipe.get('history_visual_fusion', False)
                or recipe.get('scorer_candidate_relation_top_k', 0)):
            raise ValueError('this matched body control retains global current-image fusion')
        self.heads = DenseVisualQwenDrive64Heads(
            heads, recipe['dense_branch_init'], 'global', generator_visual_fusion=True).to(device)
        self.heads.train().requires_grad_(True)
        self.body = DrivingLast4(
            'lora16', device, lora_compute_dtype='float32',
            lora_layer_indices=recipe['lora_layer_indices'],
            gradient_checkpointing=recipe.get('language_gradient_checkpointing', True))
        self.body.sdpa_backend = recipe.get('language_sdpa_backend')

    @property
    def config(self):
        return self.heads.config

    def train(self, mode=True):
        super().train(mode)
        self.body.eval()
        return self

    def load_source_heads(self, source):
        if (source['schema'] != 'qwendrive64_dense_visual_inference_v1'
                or source['step'] != 95000 or source.get('generator_updates') != 60000
                or source['recipe'].get('generator_visual_fusion', False)):
            raise ValueError('matched language tail starts from actual plainDenseG60/S35 at95k')
        missing, unexpected = self.heads.load_state_dict(source['model'], strict=False)
        if unexpected or any(not name.startswith(
                ('generator_visual_scene.', 'generator_visual_block.')) for name in missing):
            raise ValueError('source heads differ from the retained95k visual scorer')
        self.heads.initialize_generator_visual_from_scorer()

    def observed_features(self, packets):
        features = self.body.forward_packets(packets)
        batch = {key: torch.stack([feature[key] for feature in features]).to(self.body.device)
                 for key in INPUT_KEYS}
        batch['dense_prefix'] = torch.stack([
            dense_from_language_input(packet, self.body.image_token_id, self.body.merge_size)
            for packet in packets]).to(self.body.device)
        return batch

    def forward(self, packets):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            batch = self.observed_features(packets)
        with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
            return self.heads(batch, selection='scorer')

    def predict_packets(self, packets):
        return self(packets)

    def predict_features(self, features):
        batch = {key: torch.stack([feature[key] for feature in features]).to(self.body.device)
                 for key in (*INPUT_KEYS, 'dense_prefix')}
        with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
            return self.heads(batch, selection='scorer')


class DenseJointBodyPlanner:
    requires_dense_visual = True

    def __init__(self, checkpoint, device='cuda', checkpoint_data=None):
        self.device = torch.device(device)
        self.checkpoint = (torch.load(checkpoint, map_location='cpu', weights_only=False)
                           if checkpoint_data is None else checkpoint_data)
        header = self.checkpoint
        if (header.get('schema') != SCHEMA
                or header.get('backbone_checkpoint') != str(DEFAULT_CHECKPOINT)
                or header.get('base_feature_spec') != FEATURE_SPEC
                or header.get('selection') != 'scorer' or header.get('phase') != 'joint'
                or header.get('pilot_only', False)):
            raise ValueError('dense language-body inference contract differs')
        self.model = DenseJointBodyQwen64(
            header['model_config'], header['model']['heads.heads.anchors'],
            header['recipe'], self.device)
        JointBodyCheckpointView(self.model).load_state_dict(header['model'], strict=True)
        self.model.eval().requires_grad_(False)
        self.prefix = None
        torch.backends.cuda.matmul.allow_tf32 = False

    @torch.inference_mode()
    def predict_packets(self, packets):
        return self.model.predict_packets(packets)

    @torch.inference_mode()
    def predict_observed(self, rows):
        if self.prefix is None:
            self.prefix = self.model.body.native_prefix(dense_visual=True)
        # Use the exported frozen-vision backend. Adapted language blocks
        # select their declared backend inside the native wrapper.
        backend = self.checkpoint['recipe'].get('observed_vision_sdpa_backend', 'math')
        with language_attention_context(backend):
            features = [self.prefix(row) for row in rows]
        return self.model.predict_features(features)
