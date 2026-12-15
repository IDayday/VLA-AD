"""Serve the frozen action head using native AlpaSim Edge observations and RPC."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import grpc
import numpy as np
import torch
from omegaconf import OmegaConf

from alpasim_driver import main as vendor
from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel
from alpasim_driver.models.base import ModelInputValidationError, ModelPrediction
from alpasim_driver.schema import DriverConfig

from policy import ARMS, G2, auxiliary, fingerprint


class Model(Alpamayo2EdgeModel):
    def __init__(self, arm, cache, engineering):
        self.g2 = G2(arm, check_causal=engineering)
        self.trace = cache

    def predict(self, prediction_input):
        start = perf_counter()
        t0 = int(prediction_input.ego_pose_history[-1].timestamp_us)
        payload = self._prepare_sample(prediction_input, t0)
        sample = payload['sample']
        # AlpaSim's SDK packs a batch axis; the frozen SFT collator adds it itself.
        for name in ('ego_history_xyz', 'ego_history_rot'):
            value = sample[name]
            if value.shape[:3] != (1, 1, 20):
                raise ModelInputValidationError(f'Unexpected AlpaSim Edge history shape: {value.shape}')
            sample[name] = value[0]
        indices = [4, 9, 14, 19]
        xy = sample['ego_history_xyz'][0, indices, :2].numpy()
        rot = sample['ego_history_rot'][0, indices].numpy()
        history = np.column_stack((xy, np.arctan2(rot[:, 1, 0], rot[:, 0, 0])))
        states = [state for at, state in self.job.session.dynamic_states if at == t0]
        if not states or any(state != states[0] for state in states):
            raise ModelInputValidationError(f'Missing synchronized observed rig dynamics at {t0}')
        state = states[0]
        aux = auxiliary(history, prediction_input.command,
                        (state.linear_velocity.x, state.linear_velocity.y,
                         state.linear_acceleration.x, state.linear_acceleration.y))
        decision = self.job.session.inference_count - 1
        action, obs, slot = self.g2.predict(sample, t0, aux, prediction_input.inference_seed, capture=decision == 0)
        output = ModelPrediction.from_planar(action[:, :2], action[:, 2])
        output.model_t0_us = t0
        output.pose_local_to_rig_t0 = payload['origin']
        output.waypoint_timestamps_us = t0 + 500000 * np.arange(1, 9, dtype=np.uint64)
        row = {'t0_us': t0, 'decision': decision, 'seed': prediction_input.inference_seed,
               'command': int(prediction_input.command), 'observation': obs, 'plan': action.tolist(),
               'plan_sha256': fingerprint(action), 'selected_slot': slot, 'elapsed_s': perf_counter()-start}
        with (self.trace / f'{self.job.session_id}.jsonl').open('a') as sink:
            sink.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        return output


class Service(vendor.EgoDriverService):
    def _run_batch(self, batch):
        if len(batch) != 1:
            raise ValueError('One driver query per active rollout is required')
        self._model.job = batch[0]
        return super()._run_batch(batch)

    def submit_recording_ground_truth(self, request, context):
        context.abort(grpc.StatusCode.PERMISSION_DENIED, 'Ground truth is not a policy observation')

    def submit_vectorized_observation(self, request, context):
        context.abort(grpc.StatusCode.PERMISSION_DENIED, 'Vector maps are not policy observations')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('port')
    args = parser.parse_args()
    if not args.port.startswith('port='):
        parser.error('Expected a local port assignment from the AlpaSim runner')
    cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig), OmegaConf.load(args.config))
    cfg.host, cfg.port = '127.0.0.1', int(args.port.split('=', 1)[1])
    cfg.model.model_type = 'candidate4-edge-g2'
    cfg.output_dir = str(args.trace.parent / 'driver')
    if set(cfg.inference.use_cameras) != set(Model.CAMERA_IDS) or cfg.inference.context_length != 21:
        raise ValueError('Expected all six native Edge cameras at 10 Hz')
    args.trace.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)
    model = Model(args.arm, args.trace, args.engineering)
    with patch.object(vendor, '_create_model', lambda *a, **kw: model), patch.object(vendor, 'EgoDriverService', Service):
        vendor.serve(cfg)


if __name__ == '__main__':
    main()
