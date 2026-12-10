"""Current-image dense observations from the same driving-pretrained forward."""
from pathlib import Path

import torch
from torch.nn import functional as F

from tools.qwen_drive_64.prefix import (
    FEATURE_SPEC, FrozenDrivingPrefix, pool_prefix, scene_from_record,
)


DENSE_SPEC = 'qwendrive35_current3cam16x24_native_bf16_v1'
_VISUAL_TOKEN_CACHES = {}


def dense_prefix_for_recipe(recipe, device='cuda'):
    if recipe.get('backbone_family') == 'alpamayo2_edge':
        from tools.qwen_drive_64.alpamayo_prefix import FrozenAlpamayoPrefix, DEFAULT_CHECKPOINT
        return FrozenAlpamayoPrefix(recipe.get('backbone_checkpoint', DEFAULT_CHECKPOINT), device)
    if recipe.get('dense_feature_source') == 'frozen_visual_merger':
        from tools.qwen_drive_64.vision_tower_features import VisualSemanticDrivingPrefix
        return VisualSemanticDrivingPrefix(device=device, history_visual_fusion=recipe.get('history_visual_fusion',False),
                   fine_visual_information=recipe['fine_use_information'] if recipe.get('fine_scorer_enabled') else None)
    return DenseDrivingPrefix(device=device)


def visual_token_cache(directory):
    directory = Path(directory)
    if not (directory / 'vision_tokens.json').is_file():
        return None
    key = str(directory)
    if key not in _VISUAL_TOKEN_CACHES:
        from tools.qwen_drive_64.vision_token_cache import VisionTokenCache
        _VISUAL_TOKEN_CACHES[key] = VisionTokenCache(directory)
    return _VISUAL_TOKEN_CACHES[key]


def dense_feature_available(token, directory):
    if (Path(directory) / (token + '.pt')).is_file():
        return True
    cache = visual_token_cache(directory)
    return cache is not None and cache.available(token)


def dense_layout():
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 16), torch.linspace(-1, 1, 24), indexing='ij')
    return (torch.arange(3).repeat_interleave(384), torch.full((1152,), 3, dtype=torch.long),
            torch.stack([xx, yy], -1).reshape(-1, 2).repeat(3, 1))


def current_dense_pool(hidden, input_ids, grids, image_token_id, merge_size):
    locations = torch.where(input_ids[0] == image_token_id)[0]
    offset = 0; pieces = []
    for index, (temporal, height, width) in enumerate(grids.tolist()):
        if temporal != 1:
            raise ValueError('dense observations require individual observed images')
        height //= merge_size; width //= merge_size
        count = height * width; segment = locations[offset:offset + count]; offset += count
        if index % 4 == 3:
            image = hidden[0, segment].transpose(0, 1).reshape(1, hidden.shape[-1], height, width).float()
            value = F.adaptive_avg_pool2d(image, (16, 24))[0].permute(1, 2, 0).reshape(384, -1)
            pieces.append(value.to(hidden.dtype).cpu())
    result = torch.cat(pieces)
    if result.shape != (1152, 2560) or not torch.isfinite(result).all():
        raise ValueError('invalid current dense observations')
    return result


class DenseDrivingPrefix(FrozenDrivingPrefix):
    @torch.inference_mode()
    def __call__(self, row):
        scene = scene_from_record(row)
        data = self.processor(scene, with_reasoning=False, device=self.device)
        output = self.model(input_ids=data['input_ids'], pixel_values=data['pixel_values'],
                            image_grid_thw=data['image_grid_thw'],
                            mm_token_type_ids=(data['input_ids'] == self.config.vlm_config.image_token_id).long(),
                            use_cache=False)
        result = pool_prefix(output.last_hidden_state, data['input_ids'], data['image_grid_thw'],
                             self.config.vlm_config.image_token_id, self.config.image_spatial_merge_size)
        result['dense_prefix'] = current_dense_pool(output.last_hidden_state, data['input_ids'],
                                                    data['image_grid_thw'], self.config.vlm_config.image_token_id,
                                                    self.config.image_spatial_merge_size)
        result.update(ego=torch.from_numpy(scene.ego_status), feature_spec=FEATURE_SPEC,
                      backbone_checkpoint=self.checkpoint, token=row['token'], log_name=row.get('log_name', ''))
        return result


def load_dense_feature(token, features, old_features=None):
    """Reuse the completed local1312-token cache without another VLM forward."""
    cache = visual_token_cache(features)
    if cache is not None and token in cache.indices:
        return cache.batch([token], 'cpu')[0]
    old = Path(old_features) / (token + '.pt') if old_features else None
    if old is not None and old.is_file():
        from tools.qwen_drive_64.trajectory_local_geometry import CURRENT_INDICES
        record = torch.load(old, map_location='cpu', weights_only=False)
        if 'dense_prefix' in record:
            return record['dense_prefix']
        return record['prefix'][CURRENT_INDICES].clone()
    try:
        record = torch.load(Path(features) / (token + '.pt'), map_location='cpu', weights_only=False)
    except FileNotFoundError:
        # The storage mover commits the local file before removing the shared
        # copy. A reader can observe the removal after its first local lookup.
        if old is None:
            raise
        record = torch.load(old, map_location='cpu', weights_only=False)
        if 'dense_prefix' not in record:
            from tools.qwen_drive_64.trajectory_local_geometry import CURRENT_INDICES
            return record['prefix'][CURRENT_INDICES].clone()
    value = record['dense_prefix']
    if value.shape != (1152, 2560):
        raise ValueError('dense observation shape differs')
    return value
