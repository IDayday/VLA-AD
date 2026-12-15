"""Shared frozen G2 frontend and four action backends for real external sensors."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
RUNTIME = TASK / 'runtime/edge-external'
DELIVERY = TASK / 'delivery/edge-g2-actual-action'
EDGE_SOURCE = HERE.parent / 'edge_backbone'
PROPOSAL_FREEZE = TASK / 'runtime/edge-hugsim/proposals-v1/freeze.json'
ARMS = ('native-soft-mix', 'winner', 'teacher-native-soft-mix', 'expert')


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def fingerprint(array):
    if isinstance(array, torch.Tensor):
        array = array.detach().cpu().contiguous()
        header = f'{tuple(array.shape)}:{array.dtype}'.encode()
        raw = array.reshape(-1).view(torch.uint8).numpy()
    else:
        array = np.ascontiguousarray(array)
        header = f'{tuple(array.shape)}:{array.dtype}'.encode()
        raw = array.view(np.uint8)
    digest = hashlib.sha256(header)
    digest.update(raw)
    return digest.hexdigest()


def weights():
    deliver = read(DELIVERY / 'manifest.json')
    source = read(PROPOSAL_FREEZE)
    entries = source['models']
    if (source['seed'] != 271011 or source['main_actor_calibration'] != ARMS[0]
            or entries[ARMS[0]]['weights_sha256'] != deliver['checkpoint_sha256']
            or entries[ARMS[1]]['weights_sha256'] != deliver['source_generator']):
        raise ValueError('Submitted model and same-generator comparison identities differ')
    result = {arm: {'path': entry['weights'], 'sha256': entry['weights_sha256']} for arm, entry in entries.items()}
    result[ARMS[0]]['path'] = str(DELIVERY / 'weights.pt')
    return result


def auxiliary(planar, command, motion):
    planar = np.asarray(planar, dtype=np.float32)
    command = np.eye(4, dtype=np.float32)[int(command)]
    state = np.concatenate((planar.ravel(), command, np.asarray(motion, dtype=np.float32), command))
    if planar.shape != (4, 3) or state.shape != (24,) or not np.isfinite(state).all():
        raise ValueError('Expected four causal ego poses and finite physical state')
    return state


class G2:
    def __init__(self, arm, *, check_causal=False):
        sys.path.insert(0, str(EDGE_SOURCE))
        from sft import SFTFeatures
        from sft_contract import WEIGHTS_SHA256

        deliver = read(DELIVERY / 'manifest.json')
        if deliver['frozen_g2_checkpoint_sha256'] != WEIGHTS_SHA256:
            raise ValueError('Delivered G2 backbone identifier differs')
        if arm not in ARMS:
            raise ValueError(f'Unknown frozen G2 policy: {arm}')
        self.arm = arm
        self.edge = SFTFeatures()
        self.device = self.edge.device
        self.check_causal = check_causal
        self.head = None
        if arm != 'expert':
            source = DELIVERY / 'model.py'
            if sha(source) != deliver['files'][source.name]:
                raise ValueError('Delivered inference implementation has changed')
            spec = importlib.util.spec_from_file_location('c4_edge_delivery_model', source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            identity = weights()[arm]
            if sha(identity['path']) != identity['sha256']:
                raise ValueError(f'Frozen model weights changed: {arm}')
            state = torch.load(identity['path'], map_location='cpu', weights_only=True)
            self.head = module.ProposalHead(state['motion_templates']).requires_grad_(False).eval()
            self.head.load_state_dict(state, strict=True)

    @torch.inference_mode()
    def predict(self, sample, timestamp, aux, seed, *, capture=False):
        sample = {**sample, 'absolute_timestamps': sample['absolute_timestamps'] - timestamp,
                  'camera_pixel_bounds': self.edge.bounds}
        packed, cameras, offsets = self.edge.prepare_sample(sample, 0)
        if set(cameras) != {0, 1, 2, 3, 5, 6} or max(offsets) > 0 or len(offsets) != 22:
            raise ValueError('Invalid G2 camera history or a capture after the planning time')
        proof = {'camera_slots': cameras.tolist(), 'capture_offsets_us': offsets.tolist(), 'nav': sample['nav_text'][0],
                 'aux_sha256': fingerprint(aux)}
        if capture:
            order = self.edge.canonical_frame_order(sample['camera_indices'], sample['absolute_timestamps'])
            proof['capture_sha256'] = [fingerprint(sample['image_frames'][item]) for item in order]
            proof['tokens_sha256'] = {name: fingerprint(value) for name, value in packed['tokenized_data'].items()}
            proof['history_sha256'] = {name: fingerprint(packed[name]) for name in ('ego_history_xyz', 'ego_history_rot')}
        torch.manual_seed(seed)
        if self.head is None:
            inputs = self.edge.driver._helper.to_device(packed, self.device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                xyz, rotation, _ = self.edge.model.sample_trajectories_from_data(
                    data=inputs, num_traj_sets=1, num_traj_samples=1)
            if xyz.shape != (1, 1, 1, 64, 3):
                raise ValueError('Expected one native G2 expert plan at 10 Hz')
            xy = xyz[0, 0, 0, 4:40:5, :2].float()
            rot = rotation[0, 0, 0, 4:40:5].float()
            poses = torch.column_stack((xy, torch.atan2(rot[:, 1, 0], rot[:, 0, 0]))).cpu().numpy()
            slot = None
        else:
            features = self.edge.forward((packed, cameras, offsets), check_causal=self.check_causal and capture)
            z, query = (torch.from_numpy(features[name]).view(torch.bfloat16)[None] for name in ('z', 'query'))
            proposals, logits = self.head(z, query, torch.from_numpy(aux)[None])
            slot = int(logits.sigmoid().mean(-1).argmax(1)[0])
            poses = proposals[0, slot].numpy()
        if poses.shape != (8, 3) or not np.isfinite(poses).all():
            raise ValueError('The frozen head must return one finite eight-waypoint action')
        return poses, proof, slot
