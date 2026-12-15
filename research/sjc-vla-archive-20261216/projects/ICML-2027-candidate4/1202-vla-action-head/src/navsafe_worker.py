"""Serve the original IL or one direct plan over NavSafe's local stdin protocol."""
import argparse
from contextlib import redirect_stdout
from importlib import import_module, util
import json
import os
from pathlib import Path
import random
import sys
import traceback
from unittest.mock import patch

import numpy as np


def configure(cache):
    cache = Path(cache).resolve()
    for key in ('HF_HOME', 'HF_MODULES_CACHE', 'XDG_CACHE_HOME', 'TORCH_HOME', 'TMPDIR',
                'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'MPLCONFIGDIR'):
        directory = cache / key.lower()
        directory.mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(directory)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    return cache


def unpack(request):
    if set(request) != {'image_npy', 'history', 'status'}:
        raise ValueError('Expected only upstream camera, past poses, and ego status')
    return (np.load(request['image_npy'], allow_pickle=False),
            np.asarray(request['history'], dtype=np.float32), np.asarray(request['status'], dtype=np.float32))


def direct_case(rgb, history, status):
    command, dynamics = status[:4], status[4:]
    states = [{'ego2global_translation': [float(x), float(y), 0.],
               'ego2global_rotation': [float(np.cos(yaw / 2)), 0., 0., float(np.sin(yaw / 2))],
               'driving_command': command, 'ego_dynamic_state': dynamics} for x, y, yaw in history]
    aux = np.concatenate((history.ravel(), status, command))
    return {'images': [rgb], 'raw_states': states, 'token': 'navsafe-observation'}, aux


def native(args):
    source = Path(args.upstream) / 'navsafe/modelzoo/navsim/vla_server/recogdrive_server.py'
    spec = util.spec_from_file_location('navsafe_original_recogdrive', source)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ReCogDriveServer(args.vlm_path, args.checkpoint, 'small', 'small')
    return lambda rgb, history, status: model.infer(rgb, history.tolist(), status.tolist())


def direct(args, torch, cache):
    from features_online import FrozenReCogDrive

    if (args.width, args.policy_module) not in {(384, 'policy'), (1536, 'continuous_policy')}:
        raise ValueError('Width and checkpoint policy import must match the frozen head')
    head = import_module(args.policy_module).DrivingPolicy(args.checkpoint, args.device)
    if args.width == 1536:
        import raw_vlm
        if Path(args.vlm_path).resolve() != raw_vlm.VLM.resolve():
            raise ValueError('The direct head requires the same pinned public VLM')
        with patch.object(raw_vlm, 'runtime_path', lambda path: Path(path).resolve()):
            front = raw_vlm.RawVLM(args.device, runtime=cache)
        def frontend(case):
            result = front.feature_tensors(case)
            return result, result['z']
    else:
        with patch('features_online.runtime_environment', lambda: None):
            front = FrozenReCogDrive(args.device)
        def frontend(case):
            result = front.one(case, tokens=64)
            z = torch.as_tensor(result['z'], device=args.device).bfloat16().float()
            return result, z

    @torch.inference_mode()
    def predict(rgb, history, status):
        case, aux = direct_case(rgb, history, status)
        result, z = frontend(case)
        computed = torch.as_tensor(result['aux']).float().cpu().numpy()
        if (tuple(z.shape) != (64, args.width) or tuple(result['mask'].shape) != (64,)
                or not np.allclose(computed, aux, rtol=0, atol=2e-6)):
            raise ValueError('The frozen feature state diverged from the upstream exposure')
        return head.from_features(z, result['mask'], computed)
    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('native-il', 'direct'), required=True)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--vlm-path', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--policy-module', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    cache = configure(args.cache)
    with redirect_stdout(sys.stderr):
        import torch
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if args.device.startswith('cuda'):
            torch.cuda.manual_seed_all(args.seed)
        inference = native(args) if args.arm == 'native-il' else direct(args, torch, cache)
    print('READY', flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                plan = np.asarray(inference(*unpack(request)), dtype=np.float32)
            if plan.shape != (8, 3) or not np.isfinite(plan).all():
                raise ValueError('Expected one finite [8,3] output')
            response = {'trajectory': plan.tolist()}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = {'error': str(exc)}
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
