"""Isolated last4 FP32 LoRA path; existing frozen inference stays unchanged."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.qwen_drive_64.model import SceneAdapter
from tools.qwen_drive_64.prefix import FEATURE_SPEC, pool_prefix, scene_from_record


class DeterministicAdaptiveAverage(torch.autograd.Function):
    """Native forward, exact linear-map Jacobian without CUDA atomic scatter."""
    @staticmethod
    def forward(ctx, value, output_size):
        ctx.input_shape = tuple(value.shape)
        ctx.output_size = tuple(output_size)
        return F.adaptive_avg_pool2d(value, output_size)

    @staticmethod
    def backward(ctx, gradient):
        height, width = ctx.input_shape[-2:]; rows, columns = ctx.output_size
        vertical = gradient.new_zeros((rows, height))
        horizontal = gradient.new_zeros((columns, width))
        for index in range(rows):
            start = index * height // rows
            end = ((index + 1) * height + rows - 1) // rows
            vertical[index, start:end] = 1. / (end - start)
        for index in range(columns):
            start = index * width // columns
            end = ((index + 1) * width + columns - 1) // columns
            horizontal[index, start:end] = 1. / (end - start)
        # Fixed separable matrix products implement the transpose of the mean
        # over every bin, including overlapping / upsampling bins. CUDA mm
        # obeys strict determinism with the configured cuBLAS workspace.
        return vertical.T @ (gradient @ horizontal), None


def differentiable_pool_prefix(hidden, input_ids, grids, image_token_id, merge_size):
    # Reuse the original parser, identities and all forward-value checks. The
    # detached reference has no native adaptive-pooling backward edge.
    result = pool_prefix(hidden.detach(), input_ids, grids, image_token_id, merge_size)
    ids = input_ids[0]; locations = torch.where(ids == image_token_id)[0]
    values = []; offset = 0
    for index, (_, height, width) in enumerate(grids.tolist()):
        height //= merge_size; width //= merge_size; count = height * width
        segment = locations[offset:offset + count]; offset += count
        image = hidden[0, segment].transpose(0, 1).reshape(1, hidden.shape[-1], height, width).float()
        side = 8 if index % 4 == 3 else 4
        pooled = DeterministicAdaptiveAverage.apply(image, (side, side))[0].permute(1, 2, 0).reshape(-1, hidden.shape[-1])
        values.append(pooled.to(hidden.dtype))
    values.append(hidden[0, torch.where(ids != image_token_id)[0][-16:]])
    prefix = torch.cat(values).cpu()
    result['prefix'] = prefix
    return result


class FP32LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16.):
        super().__init__()
        if not isinstance(base, nn.Linear) or rank < 1:
            raise ValueError('LoRA requires a linear layer and positive rank')
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.fp32_compute = True

    def forward(self, value):
        original = self.base(value)
        if not self.fp32_compute:
            # FP32 master parameters and Adam states, BF16 low-rank matmuls.
            with torch.autocast(value.device.type, dtype=torch.bfloat16):
                delta = F.linear(F.linear(value, self.A), self.B) * self.scale
            return original + delta.to(original.dtype)
        # Keep adapter parameters and their matmuls in FP32. This path is used
        # outside the action head's BF16 autocast; zero B preserves the base.
        with torch.autocast(value.device.type, enabled=False):
            delta = F.linear(F.linear(value.float(), self.A), self.B) * self.scale
        return original + delta.to(original.dtype)


def attach_last4_lora(model, rank=8, alpha=16., layer_indices=None):
    indices = list(range(28, 32)) if layer_indices is None else list(layer_indices)
    if not indices or any(index not in range(28, 32) for index in indices):
        raise ValueError('last4 LoRA scope must remain inside the last four layers')
    return attach_language_lora(model, rank, alpha, indices)


def attach_language_lora(model, rank=8, alpha=16., layer_indices=None):
    """Adapt chosen language blocks while freezing the complete visual path."""
    model.requires_grad_(False)
    layers = model.language_model.layers
    if len(layers) != 32:
        raise ValueError('only the actual32-layer driving VLM is supported')
    indices = list(range(32)) if layer_indices is None else list(layer_indices)
    if not indices or len(set(indices)) != len(indices) or any(index not in range(32) for index in indices):
        raise ValueError('language LoRA needs distinct valid decoder layer indices')
    names = []
    for index in indices:
        layer = layers[index]
        targets = [(name, module) for name, module in layer.named_modules() if isinstance(module, nn.Linear)]
        for name, module in targets:
            parent_name, _, leaf = name.rpartition('.')
            parent = layer.get_submodule(parent_name) if parent_name else layer
            setattr(parent, leaf, FP32LoRALinear(module, rank, alpha))
            names.append(f'language_model.layers.{index}.{name}')
    if not names:
        raise ValueError('no language linear modules were adapted')
    return names


class GradientSceneAdapter(SceneAdapter):
    def forward(self, prefix, camera, time_index, spatial):
        h = self.project(prefix)
        h = h + self.camera(camera) + self.time(time_index) + self.spatial(spatial)
        return self.norm(h)


def enable_scorer_prefix_gradient(heads):
    previous = heads.scorer_scene
    adapter = GradientSceneAdapter(heads.config).to(next(previous.parameters()).device)
    adapter.load_state_dict(previous.state_dict(), strict=True)
    adapter.train(previous.training)
    heads.scorer_scene = adapter


def online_features(prefix, row):
    """Differentiable original observed-input path, without inference_mode."""
    scene = scene_from_record(row)
    data = prefix.processor(scene, with_reasoning=False, device=prefix.device)
    outputs = prefix.model(input_ids=data['input_ids'], pixel_values=data['pixel_values'],
                           image_grid_thw=data['image_grid_thw'],
                           mm_token_type_ids=(data['input_ids'] == prefix.config.vlm_config.image_token_id).long(), use_cache=False)
    result = differentiable_pool_prefix(outputs.last_hidden_state, data['input_ids'], data['image_grid_thw'],
                                        prefix.config.vlm_config.image_token_id, prefix.config.image_spatial_merge_size)
    result.update(ego=torch.from_numpy(scene.ego_status), token=row['token'],
                  feature_spec=FEATURE_SPEC + '__last4_fp32_lora_r8_alpha16_v1',
                  backbone_checkpoint=prefix.checkpoint, online_only=True)
    return result
