"""Native direct-prompt VLM features from the selected Edge joint-SFT checkpoint."""

from functools import lru_cache
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import torch

from model import EdgeFeatures
from sft_contract import BATCH, CHECKPOINT, EDGE, OPTICS, RECIPE


@lru_cache(maxsize=1)
def read_log(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


class SFTFeatures(EdgeFeatures):
    def __init__(self):
        sys.path[:0] = list(map(str, (BATCH / 'selection/code', BATCH / 'cache_opt/code', BATCH / 'code',
                                     RECIPE / 'recipes', RECIPE / 'src', EDGE / 'src', OPTICS)))
        from alpamayo2_edge import helper
        from alpamayo2_edge.sample import canonical_frame_order
        from alpamayo2edge_sft.models.utils import fuse_traj_tokens
        from cache_format import BOUNDS
        from generation import Agent, OPTIONS
        from navsim_data import observation
        from prepare import CAMERAS, FIELDS, global_planar, local_poses

        if torch.cuda.device_count() != 1:
            raise RuntimeError('Start exactly one visible physical PPU per process')
        self.device = torch.device('cuda:0')
        self.agent = Agent(CHECKPOINT, wide=False)
        self.model = self.agent.model.requires_grad_(False)
        self.vlm = self.model.vlm.model
        self.merge = self.model.config.vlm_config.vision_config.spatial_merge_size
        self.driver = SimpleNamespace(_helper=helper, DTYPE=torch.bfloat16)
        self.fuse_traj_tokens = fuse_traj_tokens
        self.canonical_frame_order = canonical_frame_order
        self.options = OPTIONS
        self.observation = observation
        self.bounds = BOUNDS
        self.cameras, self.calibration_fields = CAMERAS, FIELDS
        self.global_planar, self.local_poses = global_planar, local_poses

    @torch.inference_mode()
    def prepare(self, row):
        raw_path = Path(row['raw_path'])
        i = row['frame_index']
        frames = read_log(raw_path)[i - 3:i + 1]
        if len(frames) != 4 or frames[-1]['token'] != row['token']:
            raise ValueError(f"G2 NAVSIM frame and token disagree: {row['token']}")
        command = np.asarray(frames[-1]['driving_command'])
        if command.shape != (4,) or command.sum() != 1:
            raise ValueError(f"Invalid driving command: {row['token']}")
        poses = np.array([self.global_planar(frame) for frame in frames])
        views = []
        for frame in frames:
            cams = frame['cams']
            view = {}
            for camera in self.cameras:
                camera_data = cams[camera]
                calibration = np.concatenate([np.asarray(camera_data[field]).ravel() for field in self.calibration_fields])
                view[camera] = camera_data['data_path'], tuple(calibration)
            views.append(view)
        sample = self.observation(row['sensor_root'], views, self.local_poses(poses, poses[-1]),
                                  int(command.argmax()), False, self.bounds)
        return self.prepare_sample(sample, 0)

    @torch.inference_mode()
    def prepare_sample(self, sample, timestamp):
        """Accept a checkpoint-native sample with nominal or absolute capture times."""
        canonical = self.canonical_frame_order(sample['camera_indices'], sample['absolute_timestamps'])
        cameras = sample['camera_indices'][canonical].numpy().astype(np.uint8)
        offsets = (sample['absolute_timestamps'][canonical].numpy() - timestamp).astype(np.int32)
        if len(cameras) != 22 or np.any(offsets > 0):
            raise ValueError('Expected 22 causal camera captures')
        items = self.agent.processor.preprocess(sample, **self.options)
        row = dict(tokenized_data=items, ego_history_xyz=sample['ego_history_xyz'],
                   ego_history_rot=sample['ego_history_rot'], t0_us=timestamp, requested_t0_us=timestamp)
        batch = self.agent.collator([row])
        packed = dict(tokenized_data=batch['tokenized_data'], **batch['traj_data'])
        ids = packed['tokenized_data']['input_ids']
        anchor = self.model.config.traj_ids['future_start']
        if ids[0, -1] != anchor or ids.eq(anchor).sum() != 1:
            raise ValueError('Expected the official direct prompt to end at its single future-start anchor')
        return packed, cameras, offsets
