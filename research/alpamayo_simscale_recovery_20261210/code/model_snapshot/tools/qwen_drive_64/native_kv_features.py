"""Online unpooled K/V, semantic features and current vision from one prefill."""
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from navsim.agents.qwen_drive_64.native_kv_mot import config_for_backbone
from tools.qwen_drive_64.training_data import INPUT_KEYS


def collate_features(rows, capture_kv):
    result = {key: torch.stack([row[key] for row in rows]) for key in (*INPUT_KEYS, 'dense_prefix')}
    if capture_kv:
        maximum = max(len(row['native_prefix_mask']) for row in rows)
        result['native_prefix_mask'] = torch.stack([
            F.pad(row['native_prefix_mask'], (0, maximum-len(row['native_prefix_mask']))) for row in rows])
        result['native_kv'] = [tuple(torch.cat([
            F.pad(row['native_kv'][layer][kind], (0, 0, 0, maximum-len(row['native_prefix_mask'])))
            for row in rows], dim=0) for kind in (0, 1)) for layer in range(len(rows[0]['native_kv']))]
        for key in ('action_rope_cos', 'action_rope_sin'):
            result[key] = torch.stack([row[key] for row in rows])
    return result


class NativeKVFeatureEncoder:
    def __init__(self, family, device='cuda'):
        self.family = family
        self.device = torch.device(device)
        self.config = config_for_backbone(family)
        if family == 'alpamayo2_edge':
            from tools.qwen_drive_64.alpamayo_prefix import FrozenAlpamayoPrefix
            self.prefix = FrozenAlpamayoPrefix(device=device)
            self.native = self.prefix.vlm.model
        elif family == 'qwen_drive':
            from tools.qwen_drive_64.vision_tower_features import VisualSemanticDrivingPrefix
            self.prefix = VisualSemanticDrivingPrefix(device=device)
            self.native = self.prefix.model
        else:
            raise ValueError('Unknown driving backbone')

    def __call__(self, row, capture_kv=True):
        # Frozen observation prefill keeps the normal efficient SDPA kernels;
        # the surrounding trainable action/scorer graph uses math attention.
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
            feature = self.prefix(row, capture_kv=capture_kv)
        # The prefixes use inference_mode. Normal cloned constants can be saved
        # by trainable attention's backward without enabling VLM gradients.
        result = {key: feature[key].clone().to(self.device) for key in INPUT_KEYS}
        result['dense_prefix'] = feature['dense_prefix'].clone().to(self.device)
        if capture_kv:
            cache = self.prefix.last_kv_cache
            memory = []
            for index in self.config.source_layers:
                layer = cache.layers[index]
                key, value = layer.keys, layer.values
                if key.shape[1:] != value.shape[1:] or key.shape[1] != self.config.num_kv_heads or key.shape[-1] != self.config.head_dim:
                    raise ValueError('Native full-attention K/V geometry differs from the action expert')
                memory.append((key.detach().clone(), value.detach().clone()))
            length = memory[0][0].shape[2]
            delta = self.native.rope_deltas
            if delta is None:
                raise RuntimeError('The observed prefill did not provide native multimodal RoPE offsets')
            positions = torch.arange(64, device=self.device)[None, None].expand(3, 1, -1)
            positions = positions+length+delta.to(self.device)[None]
            with torch.no_grad():
                cos, sin = self.native.language_model.rotary_emb(memory[0][0], positions)
            result.update(native_kv=memory, native_prefix_mask=torch.ones(length, dtype=torch.bool, device=self.device),
                          action_rope_cos=cos[0].clone(), action_rope_sin=sin[0].clone())
            self.prefix.last_kv_cache = None
            del cache
        return result

    def batch(self, observations, capture_kv=True):
        rows = [self(row, capture_kv=capture_kv) for row in observations]
        return collate_features(rows, capture_kv)
