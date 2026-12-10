"""Driving-finetuned Alpamayo2-Edge features for the existing direct64 planner."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


PROJECT = Path('/mnt/project/DriveVLA-M0')
RUN = PROJECT/'artifacts/qwen_drive_64_wta_20261128'
OFFICIAL_SOURCE = RUN/'runtime/alpamayo2_edge_official/src'
DEFAULT_CHECKPOINT = RUN/'runtime/alpamayo2_edge_model'
FEATURE_SPEC = 'alpamayo2edge_native2048_direct3cam4time_current8x8_history4x4_text16_v1'
DENSE_SPEC = 'alpamayo2edge_projector_current3cam16x24_native2048_bf16_v1'


def image_tensor(value):
    if isinstance(value, (str, Path)):
        with Image.open(value) as image:
            value = np.array(image.convert('RGB'))
    elif isinstance(value, Image.Image):
        value = np.array(value.convert('RGB'))
    value = torch.as_tensor(value)
    if value.ndim != 3:
        raise ValueError('Observed camera input must be one RGB image')
    if value.shape[-1] == 3:
        value = value.permute(2, 0, 1)
    if value.shape[0] != 3 or value.dtype != torch.uint8:
        raise ValueError('Alpamayo observed images must be uint8 RGB')
    return value.contiguous()


def observed_inputs(row):
    """Keep the same three actual cameras and1.5-second observed history as Qwen."""
    statuses = row['ego_statuses']
    if len(statuses) != 4 or len(row['images']) != 4:
        raise ValueError('The matched baseline uses exactly four observed frames')
    source = np.asarray(row.get('source_history_timestamps', [-1500000, -1000000, -500000, 0]), np.float64)
    source = (source-source[-1])/1e6
    times = np.arange(-15, 1, dtype=np.float64)/10.
    poses = np.asarray([s['ego_pose'] for s in statuses], np.float64)
    poses[:, 2] = np.unwrap(poses[:, 2])
    history = np.stack([np.interp(times, source, poses[:, j]) for j in range(3)], -1)
    xyz = np.c_[history[:, :2], np.zeros(len(history))].astype(np.float32)
    rot = np.zeros((len(history), 3, 3), np.float32)
    c, s = np.cos(history[:, 2]), np.sin(history[:, 2])
    rot[:, 0, 0] = c; rot[:, 0, 1] = -s
    rot[:, 1, 0] = s; rot[:, 1, 1] = c; rot[:, 2, 2] = 1
    command = np.asarray(statuses[-1]['driving_command'], np.float32)
    navigation = ('turn left', 'go straight', 'turn right', 'go straight')[int(command.argmax())]
    frames, cameras, stamps = [], [], []
    for camera, key in ((1, 'CAM_F0'), (0, 'CAM_L0'), (2, 'CAM_R0')):
        for image, stamp in zip(row['images'], source):
            frames.append(image_tensor(image[key]))
            cameras.append(camera); stamps.append(round(float(stamp)*1e6))
    # The native tokenizer accepts T history poses. Sixteen actual/interpolated
    # observed poses produce45 delta tokens; no missing past/future is invented.
    canonical = dict(image_frames=frames, camera_indices=torch.tensor(cameras),
        absolute_timestamps=torch.tensor(stamps, dtype=torch.int64),
        camera_pixel_bounds={i: (163840, 196608) for i in (0, 1, 2)}, nav_text=[navigation])
    ego = np.r_[statuses[-1]['ego_velocity'], statuses[-1]['ego_acceleration'], command].astype(np.float32)
    return canonical, torch.from_numpy(xyz)[None, None], torch.from_numpy(rot)[None, None], torch.from_numpy(ego)


def pool_native(hidden, input_ids, grids, image_token_id, merge_size, projected):
    locations = torch.where(input_ids[0] == image_token_id)[0]
    prefix, camera, time, positions, dense = [], [], [], [], []
    offset = 0
    for i, (temporal, height, width) in enumerate(grids.tolist()):
        if temporal != 1:
            raise ValueError('The direct64 baseline uses individual observed images')
        h, w = height//merge_size, width//merge_size
        count = h*w
        segment = locations[offset:offset+count]
        side = 8 if i % 4 == 3 else 4
        image = hidden[0, segment].T.reshape(1, hidden.shape[-1], h, w).float()
        values = F.adaptive_avg_pool2d(image, (side, side))[0].permute(1, 2, 0).flatten(0, 1)
        prefix.append(values.to(hidden.dtype)); camera.extend([i//4]*len(values)); time.extend([i % 4]*len(values))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, side), torch.linspace(-1, 1, side), indexing='ij')
        positions.append(torch.stack([xx, yy], -1).flatten(0, 1))
        if i % 4 == 3:
            visual = projected[offset:offset+count].T.reshape(1, projected.shape[-1], h, w).float()
            dense.append(F.adaptive_avg_pool2d(visual, (16, 24))[0].permute(1, 2, 0).flatten(0, 1).to(hidden.dtype))
        offset += count
    text = torch.where(input_ids[0] != image_token_id)[0][-16:]
    prefix.append(hidden[0, text]); camera.extend([3]*16); time.extend([4]*16)
    positions.append(torch.stack([torch.linspace(-1, 1, 16), torch.zeros(16)], -1))
    result = dict(prefix=torch.cat(prefix).cpu(), camera_id=torch.tensor(camera),
                  time_id=torch.tensor(time), spatial_xy=torch.cat(positions),
                  prefix_mask=torch.ones(352, dtype=torch.bool), dense_prefix=torch.cat(dense).cpu())
    if result['prefix'].shape != (352, 2048) or result['dense_prefix'].shape != (1152, 2048):
        raise ValueError('The actual Alpamayo feature geometry differs from its released config')
    return result


class FrozenAlpamayoPrefix:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device='cuda'):
        if str(OFFICIAL_SOURCE) not in sys.path:
            sys.path.insert(0, str(OFFICIAL_SOURCE))
        from alpamayo2_edge.checkpoint import load_model
        from alpamayo2_edge.helper import get_processor
        released, _ = load_model(str(checkpoint), device='cpu', dtype='bfloat16', attn_implementation='sdpa')
        self.config, self.tokenizer = released.config, released.tokenizer
        self.history_tokenizer = released.history_traj_tokenizer
        self.processor = get_processor(self.tokenizer, self.config)
        self.device = torch.device(device)
        self.vlm = released.vlm.to(self.device).eval().requires_grad_(False)
        self.dimension = self.config.vlm_config.text_config.hidden_size
        self.checkpoint = str(Path(checkpoint).resolve())
        self.last_kv_cache = None
        self.projected = None
        # Retain the native language head, so explicit reasoning can be an
        # additional controlled interface. The original diffusion expert is
        # not part of our direct64 generator or scorer.
        del released
        self.capture = self.vlm.model.projector.register_forward_hook(self._capture_projected)

    def _capture_projected(self, module, inputs, output):
        self.projected = output.detach()

    def prepare(self, row):
        from alpamayo2_edge.chat_template import build_conversation
        from alpamayo2_edge.helper import _tokenize_messages, to_device
        from alpamayo2_edge.models.utils import tokenize_history_trajectory, replace_pad_token
        canonical, xyz, rot, ego = observed_inputs(row)
        messages = build_conversation(canonical, num_tokens_per_history_traj=(xyz.shape[2]-1)*3,
                                      include_camera_ids=True, system_prompt=getattr(self.config, 'system_prompt', None))
        data = _tokenize_messages(messages, self.processor, include_closed_thinking=True)
        history = tokenize_history_trajectory(self.history_tokenizer,
            dict(ego_history_xyz=xyz, ego_history_rot=rot), self.config.traj_ids['history_id0'])
        data['input_ids'] = replace_pad_token(data['input_ids'], history, self.config.traj_ids['history_pad'])
        return to_device(data, self.device, torch.bfloat16), ego

    @torch.inference_mode()
    def __call__(self, row, capture_kv=False):
        data, ego = self.prepare(row)
        self.projected = None
        output = self.vlm.model(**data, use_cache=capture_kv)
        result = pool_native(output.last_hidden_state, data['input_ids'], data['image_grid_thw'],
                             self.config.vlm_config.image_token_id,
                             self.config.vlm_config.vision_config.spatial_merge_size, self.projected)
        self.last_kv_cache = output.past_key_values if capture_kv else None
        result.update(ego=ego, feature_spec=FEATURE_SPEC, dense_feature_spec=DENSE_SPEC,
                      backbone_checkpoint=self.checkpoint, token=row['token'], log_name=row.get('log_name', ''),
                      reasoning_mode='observation_prefill', explicit_reasoning_generated=False)
        if 'gt_trajectory' in row:
            result['gt_trajectory'] = torch.tensor(row['gt_trajectory'], dtype=torch.float32)
        self.projected = None
        return result
