"""Extract calibrated, causal token representations from the released Edge VLM."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch


ALPAMAYO = Path('/mnt/workspace/Alpamayo')
ARCHIVE = ALPAMAYO / '1126-edge-single-85/checkpoints/v023-stock-rig-motion'
POLICY = ARCHIVE / 'policy'
CHECKPOINT = ALPAMAYO / 'public/models/Alpamayo2-Edge'
FRAMES, REGIONS, WIDTH = 22, 6, 2048


class EdgeFeatures:
    def __init__(self):
        sys.path[:0] = [str(POLICY), str(POLICY / 'runtime')]
        import infer_edge as archived
        from camera_geometry import apply_geometry
        from alpamayo2_edge.models.utils import fuse_traj_tokens
        from alpamayo2_edge.sample import canonical_frame_order

        if torch.cuda.device_count() != 1:
            raise RuntimeError('Start exactly one visible physical PPU per process')
        self.device = torch.device('cuda:0')
        self.archived = archived
        self.apply_geometry = apply_geometry
        self.fuse_traj_tokens = fuse_traj_tokens
        self.canonical_frame_order = canonical_frame_order
        self.cfg = json.loads((POLICY / 'config.json').read_text())
        archived.actor.PROJECT = ALPAMAYO
        self.driver = archived.load_native(archived.actor, self.cfg)
        self.model = self.driver._model.eval().requires_grad_(False)
        self.vlm = self.model.vlm.model
        self.merge = self.model.config.vlm_config.vision_config.spatial_merge_size

    @torch.inference_mode()
    def prepare(self, row):
        locator = {k: row[k] for k in ('token', 'frame_index', 'raw_path', 'sensor_root')}
        inputs = self.archived.infer.observations(locator, self.cfg['model'], self.driver.camera_ids)
        self.apply_geometry(inputs, locator, self.driver, self.cfg)
        inputs['ego_pose_history'] = self.archived.curved_history(inputs['ego_pose_history'])
        timestamp = inputs['navigation'].timestamp_us
        prediction = self.archived.infer.PredictionInput(**inputs, inference_seed=0)
        sample = self.driver._prepare_sample(prediction, timestamp)['sample']
        return self.prepare_sample(sample, timestamp)

    @torch.inference_mode()
    def prepare_sample(self, sample, timestamp):
        """Accept the Edge driver's raw causal sample, including for deployment."""
        canonical = self.canonical_frame_order(sample['camera_indices'], sample['absolute_timestamps'])
        cameras = sample['camera_indices'][canonical].numpy().astype(np.uint8)
        offsets = (sample['absolute_timestamps'][canonical].numpy() - timestamp).astype(np.int32)
        if len(cameras) != FRAMES or np.any(offsets > 0):
            raise ValueError('Expected 22 causal camera captures')
        packed = self.driver._helper.prepare_model_inputs(
            sample, self.model.config, self.model.tokenizer, processor=self.driver._processor,
        )
        return packed, cameras, offsets

    @torch.inference_mode()
    def forward(self, prepared, *, check_causal=False):
        packed, cameras, offsets = prepared
        tokens = packed['tokenized_data']
        grid = tokens['image_grid_thw'].numpy().copy()
        image_id = self.model.config.vlm_config.image_token_id
        vision = tokens['input_ids'][0] == image_id
        positions = vision.nonzero().flatten()
        if grid.shape != (FRAMES, 3) or (grid[:, 0] != 1).any() or (grid[:, 1:] % self.merge).any():
            raise ValueError('Unexpected native image token grid')
        spatial = grid[:, 1:] // self.merge
        counts = spatial.prod(axis=1)
        if vision.sum().item() != counts.sum():
            raise ValueError('Image positions and grids disagree')
        blocks = torch.tensor_split(positions, np.cumsum(counts)[:-1].tolist())
        if any(not torch.all(block[1:] == block[:-1] + 1) for block in blocks):
            raise ValueError('Unexpected gap inside a native image token block')
        history_start = self.model.tokenizer.convert_tokens_to_ids('<|traj_history_start|>')
        history = (tokens['input_ids'][0] == history_start).nonzero().flatten()
        if len(history) != 1 or history.item() <= positions[-1].item():
            raise ValueError('Expected all images before the ego history and route text')

        data = self.driver._helper.to_device(packed, self.device)
        inputs = data['tokenized_data']
        ids = self.fuse_traj_tokens(
            self.model.history_traj_tokenizer, self.model.future_traj_tokenizer,
            inputs['input_ids'], {k: data[k] for k in ('ego_history_xyz', 'ego_history_rot')},
            self.model.config.traj_ids,
        )
        inputs['input_ids'] = ids
        inputs.setdefault('attention_mask', torch.ones_like(ids))
        with torch.autocast('cuda', dtype=self.driver.DTYPE):
            hidden = self.vlm(**inputs, use_cache=False).last_hidden_state[0]
            if check_causal:
                counterfactual = dict(inputs)
                counterfactual['input_ids'] = ids.clone()
                cut = int(history.item()) + 1
                counterfactual['input_ids'][:, cut:] = 0
                changed = self.vlm(**counterfactual, use_cache=False).last_hidden_state[0]
                if not torch.equal(hidden[positions], changed[positions]) or torch.equal(hidden[-1], changed[-1]):
                    raise RuntimeError('Image prefix must be invariant to changing ego/route suffix')
            regions = []
            for block, (height, width) in zip(blocks, spatial, strict=True):
                image = hidden[block].reshape(int(height), int(width), WIDTH).float()
                for row in torch.tensor_split(image, 2, dim=0):
                    regions.extend(part.mean(dim=(0, 1)) for part in torch.tensor_split(row, 3, dim=1))
            z = torch.stack(regions).to(torch.bfloat16)
            query = hidden[-1].to(torch.bfloat16)
        if z.shape != (FRAMES * REGIONS, WIDTH) or query.shape != (WIDTH,):
            raise ValueError('Unexpected final VLM representation shape')
        # Save BF16 storage bits in NumPy without a lossy FP16 conversion.
        z, query = (value.view(torch.uint16).cpu().numpy() for value in (z, query))
        if any(((value & 0x7f80) == 0x7f80).any() for value in (z, query)):
            raise ValueError('Nonfinite BF16 Edge representation')
        return dict(z=z, query=query, camera=cameras, capture_offset_us=offsets,
                    grid_hw=spatial.astype(np.uint8))

    def __call__(self, row):
        start = monotonic()
        packed = self.prepare(row)
        prepared = monotonic()
        result = self.forward(packed)
        return result, (prepared - start, monotonic() - prepared)
