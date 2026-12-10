"""Frozen driving vision tokens before any language decoder layer."""
import gc
from dataclasses import replace

import torch
from torch.nn import functional as F

from tools.qwen_drive_64.prefix import FEATURE_SPEC, FrozenDrivingPrefix, pool_prefix, scene_from_record


VISION_SPEC = 'qwendrive35_frozen_visual_merger_current3cam16x24_bf16_v1'
VISION_SHAPE = (1152, 2560)


def pool_visual_tokens(tokens, grids, merge_size, current_indices, pooled_shape=(16, 24)):
    pieces = []; offset = 0
    for index, (temporal, height, width) in enumerate(grids.tolist()):
        if temporal != 1:
            raise ValueError('current visual memory uses individual observed images')
        height //= merge_size; width //= merge_size
        count = height * width
        if index in current_indices:
            image = tokens[offset:offset + count].T.reshape(1, tokens.shape[-1], height, width).float()
            value = F.adaptive_avg_pool2d(image, pooled_shape)[0].permute(1, 2, 0).reshape(pooled_shape[0]*pooled_shape[1], -1)
            pieces.append(value.to(tokens.dtype))
        offset += count
    result = torch.cat(pieces)
    if result.shape != (3*pooled_shape[0]*pooled_shape[1], VISION_SHAPE[1]):
        raise ValueError('visual memory shape differs from the declared three-camera grid')
    return result.cpu()


class FrozenCurrentVision:
    """Cache only the three current images; no language decoder is run."""
    def __init__(self, device='cuda'):
        prefix = FrozenDrivingPrefix(device=device)
        self.device = prefix.device; self.checkpoint = prefix.checkpoint
        self.processor = prefix.processor; self.config = prefix.config
        self.visual = prefix.model.visual.eval().requires_grad_(False)
        del prefix
        gc.collect(); torch.cuda.empty_cache()

    @torch.inference_mode()
    def __call__(self, row):
        scene = scene_from_record(row)
        # The native processor chooses the current-image budget for the last
        # frame of each view. Retaining that frame alone therefore keeps the
        # exact per-image preprocessing while avoiding nine unused JPEGs and
        # all prompt/history tensor construction.
        current = replace(scene, views={view: [frames[-1]] for view, frames in scene.views.items()})
        pixels, grids, _ = self.processor.encode_images(current)
        current_grids = grids.to(self.device)
        current_pixels = pixels.to(device=self.device, dtype=self.visual.dtype)
        output = self.visual(current_pixels, grid_thw=current_grids, return_dict=True)
        return pool_visual_tokens(output.pooler_output, current_grids,
                                  self.config.image_spatial_merge_size, (0, 1, 2))


class VisualSemanticDrivingPrefix(FrozenDrivingPrefix):
    """One observed VLM forward supplies semantic and pre-LLM visual memory."""
    def __init__(self, *args, history_visual_fusion=False, fine_visual_information=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.history_visual_fusion = history_visual_fusion
        self.fine_visual_information=fine_visual_information;self.fine_visual_encoder=None

    @torch.inference_mode()
    def __call__(self, row, capture_kv=False):
        scene = scene_from_record(row)
        data = self.processor(scene, with_reasoning=False, device=self.device)
        captured = {}
        def collect(module, args, output):
            captured['tokens'] = output.pooler_output
        handle = self.model.visual.register_forward_hook(collect)
        try:
            output = self.model(input_ids=data['input_ids'], pixel_values=data['pixel_values'],
                                image_grid_thw=data['image_grid_thw'],
                                mm_token_type_ids=(data['input_ids'] == self.config.vlm_config.image_token_id).long(),
                                use_cache=capture_kv)
        finally:
            handle.remove()
        self.last_kv_cache = output.past_key_values if capture_kv else None
        result = pool_prefix(output.last_hidden_state, data['input_ids'], data['image_grid_thw'],
                             self.config.vlm_config.image_token_id, self.config.image_spatial_merge_size)
        result['dense_prefix'] = pool_visual_tokens(captured['tokens'], data['image_grid_thw'],
                                                    self.config.image_spatial_merge_size, (3, 7, 11))
        if self.history_visual_fusion:
            from tools.qwen_drive_64.history_visual_features import observed_history_motion, HISTORY_SPEC
            result.update(history_prefix=pool_visual_tokens(captured['tokens'],data['image_grid_thw'],
                     self.config.image_spatial_merge_size,(2,6,10),(8,12)),
                     history_motion=observed_history_motion(row),history_feature_spec=HISTORY_SPEC)
        result.update(ego=torch.from_numpy(scene.ego_status), feature_spec=FEATURE_SPEC,
                      dense_feature_spec=VISION_SPEC, backbone_checkpoint=self.checkpoint,
                      token=row['token'], log_name=row.get('log_name', ''))
        if self.fine_visual_information is not None:
            if self.fine_visual_information:
                if self.fine_visual_encoder is None:
                    from tools.qwen_drive_64.fine_scorer_features import FrozenDinoCurrent
                    self.fine_visual_encoder=FrozenDinoCurrent(self.device)
                result['fine_visual_prefix']=self.fine_visual_encoder(row)
            else:result['fine_visual_prefix']=torch.zeros((1152,384),dtype=torch.bfloat16)
        return result
