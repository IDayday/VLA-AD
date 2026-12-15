"""Keep one official Edge instance resident on the assigned PPU."""

import argparse
import io
import json
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

from alpamayo2_edge import helper
from alpamayo2_edge.checkpoint import load_model


TENSORS = ('image_frames', 'camera_indices', 'absolute_timestamps', 'ego_history_xyz', 'ego_history_rot')


def predict(payload, model, processor, device):
    with np.load(io.BytesIO(payload), allow_pickle=False) as request:
        data = {key: torch.from_numpy(request[key]) for key in TENSORS}
        navigation = str(request['nav_text'].item())
        data['nav_text'] = [navigation]
        seed = int(request['seed'].item())
        frame = int(request['frame'].item())
        padding = int(request['camera_padded'].item())
    started = time.monotonic()
    torch.manual_seed(seed)
    prepared = helper.prepare_model_inputs(data, model.config, model.tokenizer, processor=processor)
    prepared = helper.to_device(prepared, device=device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        xyz, rotations, _, extra = model.sample_trajectories_from_data(
            prepared, num_traj_sets=1, num_traj_samples=1, max_generation_length=512,
            diffusion_kwargs={'inference_step': 10}, return_extra=True,
        )
    poses = xyz[0, 0, 0].float().cpu().numpy()
    if poses.shape != (64, 3) or not np.isfinite(poses).all() or rotations.shape[-3:] != (64, 3, 3):
        raise RuntimeError('The checkpoint returned an invalid trajectory')
    return {
        'frame': frame,
        'seed': seed,
        'input_frames': len(data['camera_indices']),
        'camera_padded': padding,
        'ego_padded': max(0, 19 - frame),
        'image_shape': list(data['image_frames'].shape),
        'navigation': navigation,
        'reasoning': str(extra['cot'][0, 0, 0]),
        'trajectory': poses[:, :2].tolist(),
        'seconds': time.monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('address')
    parser.add_argument('ready', type=Path)
    args = parser.parse_args()
    device = torch.device('cuda:0')
    model, _ = load_model(args.checkpoint, local_files_only=True, device=str(device),
                          dtype='bfloat16', attn_implementation='sdpa')
    processor = helper.get_processor(model.tokenizer, model.config)
    with Listener('\0' + args.address, family='AF_UNIX') as listener:
        args.ready.touch()
        while True:
            with listener.accept() as client:
                try:
                    result = predict(client.recv_bytes(32 * 1024**2), model, processor, device)
                except (EOFError, OSError):
                    continue
                except Exception as exc:
                    traceback.print_exc()
                    result = {'error': f'{type(exc).__name__}: {exc}'}
                try:
                    client.send_bytes(json.dumps(result, allow_nan=False).encode())
                except (BrokenPipeError, ConnectionResetError):
                    continue


if __name__ == '__main__':
    main()
