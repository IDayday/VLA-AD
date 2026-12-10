"""Joint G/S on a trainable native suffix and lossless observed inputs."""
from collections import OrderedDict
from contextlib import nullcontext
import gc
import os

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from navsim.agents.qwen_drive_64.model import ModelConfig, QwenDrive64Heads
from tools.qwen_drive_64.joint_heads import JointQwenDrive64Heads
from tools.qwen_drive_64.prefix import DEFAULT_CHECKPOINT, FEATURE_SPEC, FrozenDrivingPrefix
from tools.qwen_drive_64.prefix_last4_cache import tensor_tree
from tools.qwen_drive_64.trainable_prefix import (
    FP32LoRALinear, GradientSceneAdapter, attach_language_lora, differentiable_pool_prefix,
)
from tools.qwen_drive_64.training_data import INPUT_KEYS


SCHEMA = 'qwendrive64_joint_last4_body_inference_v1'
LANGUAGE_SCHEMA = 'qwendrive64_joint_language_body_inference_v2'
BODY_SCHEMAS = (SCHEMA, LANGUAGE_SCHEMA)
MODES = ('lora16', 'direct_last4_fp32', 'direct_last1_fp32')


def language_attention_context(backend):
    if backend is None:
        return nullcontext()
    if backend == 'math':
        return sdpa_kernel(SDPBackend.MATH)
    if backend == 'flash':
        return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    if backend == 'flash_or_math':
        return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
    raise ValueError('unknown native language SDPA backend')


class NativeSuffixAutocast(nn.Module):
    """Only adapted layers use AMP; the immutable native stem stays unchanged."""
    def __init__(self, layer, sdpa_backend=None):
        super().__init__()
        self.layer = layer
        self.sdpa_backend = sdpa_backend

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__('layer'), name)

    def forward(self, hidden, **kwargs):
        with language_attention_context(self.sdpa_backend), torch.autocast(
                hidden.device.type, dtype=torch.bfloat16):
            return self.layer(hidden, **kwargs)


class DrivingLast4(nn.Module):
    """Native language blocks; retain historical last4 checkpoint indices."""
    def __init__(self, mode, device, lora_compute_dtype='float32', lora_layer_indices=None,
                 gradient_checkpointing=False):
        super().__init__()
        if mode not in MODES:
            raise ValueError('unknown joint suffix mode')
        prefix = FrozenDrivingPrefix(device=device)
        indices = list(range(28, 32)) if lora_layer_indices is None else list(lora_layer_indices)
        self.start_layer = 0 if mode == 'lora16' and indices and min(indices) < 28 else 28
        self.gradient_checkpointing = gradient_checkpointing
        self.batched_prefill = os.environ.get('QWEN64_LANGUAGE_BATCHED_PREFILL') == '1'
        self.last_prefill_group_sizes = []
        self.last_prefill_padding_tokens = 0
        if mode == 'lora16':
            self.adapted_modules = attach_language_lora(prefix.model, rank=16, alpha=32.,
                                                        layer_indices=indices)
            if lora_compute_dtype not in ('float32', 'bfloat16'):
                raise ValueError('unsupported LoRA compute dtype')
            for module in prefix.model.language_model.layers[self.start_layer:32].modules():
                if isinstance(module, FP32LoRALinear):
                    module.fp32_compute = lora_compute_dtype == 'float32'
        else:
            self.adapted_modules = []
            indices = (31,) if mode == 'direct_last1_fp32' else range(28, 32)
            for index in indices:
                prefix.model.language_model.layers[index].float().requires_grad_(True)
        self.layers = nn.ModuleList(prefix.model.language_model.layers[self.start_layer:32])
        self.trainable_language_layers = tuple(self.start_layer + index for index, layer in enumerate(self.layers)
                                                if any(parameter.requires_grad for parameter in layer.parameters()))
        self.can_use_cut31 = min(self.trainable_language_layers) >= 31
        self.norm = prefix.model.language_model.norm.requires_grad_(False)
        self.mode = mode
        self.image_token_id = prefix.config.vlm_config.image_token_id
        self.merge_size = prefix.config.image_spatial_merge_size
        self.eval()
        trainable = {key: value for key, value in self.named_parameters() if value.requires_grad}
        if (not trainable or any(not key.startswith('layers.') for key in trainable)
                or (mode == 'lora16' and any(not key.endswith(('.A', '.B')) for key in trainable))):
            raise ValueError('trainable body escaped the selected language decoder scope')
        # No runtime object retains the frozen visual encoder. Broader LoRA
        # retains the full language stack, fed by cached observed inputs.
        del prefix
        gc.collect()
        torch.cuda.empty_cache()

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, packet):
        # read_packet already handles the stored packet on its single read.
        values = tensor_tree(packet, self.device)
        hidden = values['hidden_input']
        cut = packet['cut_layer']
        if (cut not in (0, 28, 31) or cut < self.start_layer
                or any(index < cut for index in self.trainable_language_layers)):
            raise ValueError('observed cut would bypass a trainable language layer')
        hidden = self._forward_hidden(hidden, values['layer_kwargs'], cut)
        result = differentiable_pool_prefix(hidden, values['input_ids'], values['image_grid_thw'],
                                            self.image_token_id, self.merge_size)
        result['ego'] = packet['ego']
        return result

    def _forward_hidden(self, hidden, layer_kwargs, cut):
        backend = getattr(self, 'sdpa_backend', None)
        def checkpoint_contexts():
            return language_attention_context(backend), language_attention_context(backend)
        for layer, kwargs in zip(self.layers[cut - self.start_layer:], layer_kwargs):
            if (self.gradient_checkpointing and torch.is_grad_enabled()
                    and (hidden.requires_grad or any(parameter.requires_grad for parameter in layer.parameters()))):
                hidden = activation_checkpoint(
                    layer, hidden, use_reentrant=False, preserve_rng_state=True,
                    context_fn=checkpoint_contexts, **kwargs)
            else:
                with language_attention_context(backend):
                    hidden = layer(hidden, **kwargs)
        hidden = self.norm(hidden)
        return hidden

    def forward_packets(self, packets):
        """Batch native causal prefills, keeping each scene's rotary inputs.

        Stateless layer0 packets with no explicit masks can share a batch
        with right-padded tails. Native causal attention cannot read those
        future positions, and pooling discards them. Other packet interfaces
        retain separate equal-length groups and their original masks.
        """
        def can_pad_tail(packet):
            if packet['cut_layer'] != 0:
                return False
            for layer in self.layers:
                if hasattr(layer, 'self_attn') and not layer.self_attn.is_causal:
                    return False
            return all(kwargs.get('attention_mask') is None
                       and kwargs.get('position_ids') is None
                       and kwargs.get('past_key_values') is None
                       and kwargs.get('use_cache') in (None, False)
                       and kwargs.get('is_causal') in (None, True)
                       and set(kwargs).issubset({'position_embeddings', 'attention_mask',
                                                'position_ids', 'past_key_values', 'use_cache', 'is_causal'})
                       for kwargs in packet['layer_kwargs'])

        groups = {}
        for index, packet in enumerate(packets):
            hidden = packet['hidden_input']
            tail_padding = self.batched_prefill and can_pad_tail(packet)
            shape = (hidden.shape[0], None if tail_padding else hidden.shape[1], hidden.shape[2])
            groups.setdefault((packet['cut_layer'], shape, hidden.dtype, tail_padding), []).append(index)
        result = [None] * len(packets)
        self.last_prefill_group_sizes = []
        self.last_prefill_padding_tokens = 0
        for indices in groups.values():
            if not self.batched_prefill or len(indices) == 1:
                for index in indices:
                    result[index] = self.forward(packets[index])
                    self.last_prefill_group_sizes.append(1)
                continue
            values = [tensor_tree(packets[index], self.device) for index in indices]
            lengths = [item['hidden_input'].shape[1] for item in values]
            maximum_length = max(lengths)
            cut = packets[indices[0]]['cut_layer']
            if (cut not in (0, 28, 31) or cut < self.start_layer
                    or any(index < cut for index in self.trainable_language_layers)):
                raise ValueError('observed cut would bypass a trainable language layer')
            # Repeated native arguments share storage in each captured
            # packet. Concatenate each shared tensor only once for all32 blocks.
            memo = {}

            def merge(items):
                first = items[0]
                if isinstance(first, torch.Tensor):
                    same_shape = all(isinstance(item, torch.Tensor) and item.shape == first.shape
                                     and item.dtype == first.dtype and item.shape[0] == 1 for item in items)
                    sequence_tensors = all(isinstance(item, torch.Tensor) and item.ndim == 3
                                           and item.dtype == first.dtype and item.shape[0] == 1
                                           and item.shape[1] == lengths[i] and item.shape[2] == first.shape[2]
                                           for i, item in enumerate(items))
                    if not same_shape and not sequence_tensors:
                        raise ValueError('native batched argument requires a leading singleton scene axis')
                    key = tuple(id(item) for item in items)
                    if key not in memo:
                        memo[key] = torch.cat([
                            torch.nn.functional.pad(item, (0, 0, 0, maximum_length-lengths[i]))
                            if sequence_tensors else item for i, item in enumerate(items)], dim=0)
                    return memo[key]
                if isinstance(first, dict):
                    if not all(isinstance(item, dict) and item.keys() == first.keys() for item in items):
                        raise ValueError('native decoder argument keys differ')
                    return {key: merge([item[key] for item in items]) for key in first}
                if isinstance(first, (tuple, list)):
                    if not all(type(item) is type(first) and len(item) == len(first) for item in items):
                        raise ValueError('native decoder argument structures differ')
                    return type(first)(merge([item[i] for item in items]) for i in range(len(first)))
                if not all(type(item) is type(first) and item == first for item in items):
                    raise ValueError('native decoder static arguments differ')
                return first

            kwargs = merge([item['layer_kwargs'] for item in values])
            hidden = self._forward_hidden(torch.cat([
                torch.nn.functional.pad(item['hidden_input'], (0, 0, 0, maximum_length-lengths[i]))
                for i, item in enumerate(values)], 0),
                                          kwargs, cut)
            for slot, index in enumerate(indices):
                feature = differentiable_pool_prefix(
                    hidden[slot:slot+1, :lengths[slot]], values[slot]['input_ids'], values[slot]['image_grid_thw'],
                    self.image_token_id, self.merge_size)
                feature['ego'] = packets[index]['ego']
                result[index] = feature
            self.last_prefill_group_sizes.append(len(indices))
            self.last_prefill_padding_tokens += maximum_length*len(indices)-sum(lengths)
        return result

    def native_prefix(self, dense_visual=False):
        """Reload the immutable full stem and install these exact trained layers."""
        if dense_visual:
            from tools.qwen_drive_64.vision_tower_features import VisualSemanticDrivingPrefix
            prefix = VisualSemanticDrivingPrefix(device=self.device)
        else:
            prefix = FrozenDrivingPrefix(device=self.device)
        for index, layer in enumerate(self.layers):
            native_index = self.start_layer + index
            adapted = (self.mode == 'direct_last4_fp32'
                       or self.mode == 'direct_last1_fp32' and native_index == 31) or any(
                isinstance(module, FP32LoRALinear) for module in layer.modules())
            prefix.model.language_model.layers[native_index] = (
                NativeSuffixAutocast(layer, getattr(self, 'sdpa_backend', None)) if adapted else layer)
        prefix.model.language_model.norm = self.norm
        prefix.model.eval()
        return prefix


class JointBodyQwen64(nn.Module):
    def __init__(self, model_config, anchors, mode, device, lora_compute_dtype='float32', lora_layer_indices=None,
                 language_gradient_checkpointing=False):
        super().__init__()
        # Build the same fresh seeded heads before loading the large body.
        self.heads = JointQwenDrive64Heads(ModelConfig(**model_config), anchors).to(device)
        for name in ('generator_scene', 'scorer_scene'):
            previous = getattr(self.heads, name)
            adapter = GradientSceneAdapter(self.heads.config).to(device)
            adapter.load_state_dict(previous.state_dict(), strict=True)
            setattr(self.heads, name, adapter)
        self.heads.set_joint_training()
        self.body = DrivingLast4(mode, device, lora_compute_dtype=lora_compute_dtype,
                                lora_layer_indices=lora_layer_indices,
                                gradient_checkpointing=language_gradient_checkpointing)

    @property
    def config(self):
        return self.heads.config

    def train(self, mode=True):
        super().train(mode)
        # The native suffix has no stochastic augmentation/dropout. Gradients
        # remain enabled; eval here preserves the original prefill interface.
        self.body.eval()
        return self

    def observed_features(self, packets):
        features = self.body.forward_packets(packets)
        return {key: torch.stack([feature[key] for feature in features]).to(self.body.device)
                for key in INPUT_KEYS}

    def forward(self, packets):
        if isinstance(packets, dict):
            # Full-data head warmup uses the original observed features. Body
            # parameters stay registered with DDP and are unused in this path.
            batch = {key: packets[key] for key in INPUT_KEYS}
            with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
                return self.heads(batch)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            batch = self.observed_features(packets)
        with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
            return self.heads(batch)

    def predict_features(self, features):
        batch = {key: torch.stack([feature[key] for feature in features]).to(self.body.device)
                 for key in INPUT_KEYS}
        with sdpa_kernel(SDPBackend.MATH), torch.autocast('cuda', dtype=torch.bfloat16):
            return QwenDrive64Heads.forward(self.heads, batch, selection='scorer')

    def predict_packets(self, packets):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            features = [self.body(packet) for packet in packets]
        return self.predict_features(features)


class JointBodyCheckpointView:
    """Reuse the standard recovery API without repeatedly saving the frozen base."""
    def __init__(self, model):
        self.model = model

    def state_dict(self):
        trainable_body = {'body.' + key for key, value in self.model.body.named_parameters() if value.requires_grad}
        return OrderedDict((key, value) for key, value in self.model.state_dict().items()
                           if key.startswith('heads.') or key in trainable_body)

    def load_state_dict(self, state, strict=True):
        expected = self.state_dict()
        if not strict or state.keys() != expected.keys():
            raise ValueError('joint body checkpoint differs from all heads plus exact trainable suffix')
        complete = self.model.state_dict()
        complete.update(state)
        return self.model.load_state_dict(complete, strict=True)


def optimizer_for_joint_body(model, recipe):
    groups = {}
    for name, value in model.named_parameters():
        if value.requires_grad:
            role = 'body' if name.startswith('body.') else 'heads'
            groups.setdefault((role, value.ndim >= 2), []).append(value)
    return torch.optim.AdamW([
        {'params': values, 'name': role + ('.decay' if decay else '.no_decay'),
         'lr': recipe['body_learning_rate'] if role == 'body' else recipe['learning_rate'],
         'weight_decay': recipe['weight_decay'] if decay else 0.}
        for (role, decay), values in groups.items()
    ], betas=tuple(recipe['betas']), fused=bool(recipe.get('fused_adamw', True)))


class JointBodyPlanner:
    """Public observed-only native policy; no teacher data or future inputs."""
    def __init__(self, checkpoint, device='cuda', checkpoint_data=None):
        self.device = torch.device(device)
        self.checkpoint = (torch.load(checkpoint, map_location='cpu', weights_only=False)
                           if checkpoint_data is None else checkpoint_data)
        header = self.checkpoint
        if (header.get('schema') not in BODY_SCHEMAS or header.get('backbone_checkpoint') != str(DEFAULT_CHECKPOINT)
                or header.get('base_feature_spec') != FEATURE_SPEC or header.get('body_mode') not in MODES
                or header.get('selection') != 'scorer' or header.get('phase') != 'joint'):
            raise ValueError('joint body inference contract differs')
        self.model = JointBodyQwen64(header['model_config'], header['model']['heads.anchors'],
                                     header['body_mode'], self.device,
                                     lora_compute_dtype=header['recipe'].get('lora_compute_dtype', 'float32'),
                                     lora_layer_indices=header['recipe'].get('lora_layer_indices'),
                                     language_gradient_checkpointing=header['recipe'].get('language_gradient_checkpointing', False))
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
            self.prefix = self.model.body.native_prefix()
        features = [self.prefix(row) for row in rows]
        return self.model.predict_features(features)

    def infer(self, row):
        output = self.predict_observed([row])
        trajectory = output['trajectory'][0].float().cpu().numpy()
        if trajectory.shape != (8, 3) or not torch.isfinite(output['trajectory']).all():
            raise ValueError('joint body policy produced invalid final coordinates')
        return trajectory
