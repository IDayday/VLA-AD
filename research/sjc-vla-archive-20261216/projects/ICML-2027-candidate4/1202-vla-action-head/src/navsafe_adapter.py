"""Wrap the upstream ReCogDrive sensor adapter for both arms of NavSafe-∞."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np
from navsafe.policy.registry import register_policy
from navsafe.policy.sensor.recogdrive import ReCogDriveAdapter
from navsafe.policy.sensor.vla_client import VLASubprocessClient, vla_python


def checked_input(observation):
    if set(observation) != {'image_npy', 'history', 'status'}:
        raise ValueError('Unexpected NavSafe observation fields')
    rgb = np.load(observation['image_npy'], allow_pickle=False)
    history = np.asarray(observation['history'], dtype='<f4')
    status = np.asarray(observation['status'], dtype='<f4')
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError('Expected upstream CAM_F0 RGB uint8')
    if history.shape != (4, 3) or status.shape != (8,) or not np.isfinite(np.r_[history.ravel(), status]).all():
        raise ValueError('Malformed ego input from upstream')
    if set(status[:4]) - {0., 1.} or status[:4].sum() != 1 or np.any(history[-1] != 0):
        raise ValueError('Expected one command and local poses anchored at the current pose')
    return rgb, history, status


def observation_digest(rgb, history, status):
    digest = hashlib.sha256()
    digest.update(np.asarray(rgb.shape, dtype='<i8').tobytes())
    for value in (rgb, history, status):
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


class ObservedReCogDrive(ReCogDriveAdapter):
    arm = None

    def load_model(self):
        worker = Path(__file__).with_name('navsafe_worker.py')
        self.client = VLASubprocessClient(vla_python(), str(worker), [
            '--arm', self.arm, '--checkpoint', self.checkpoint_path,
            '--upstream', str(Path(sys.modules['navsafe'].__file__).resolve().parents[1]),
            '--vlm-path', self.vlm_path, '--seed', os.environ['C4_NAVSAFE_SEED'],
            '--cache', os.environ['C4_NAVSAFE_WORKER_CACHE'],
            '--device', os.environ.get('C4_NAVSAFE_ACTOR_DEVICE', 'cuda:0'),
            '--policy-module', os.environ.get('C4_NAVSAFE_POLICY_MODULE', 'continuous_policy'),
            '--width', os.environ.get('C4_NAVSAFE_FEATURE_WIDTH', '1536'),
        ])
        self.model = self.client

    def prepare_input(self, images, ego_state, scenario_data, frame_id):
        if 'CAM_F0' not in images or images['CAM_F0'] is None:
            raise ValueError('Upstream did not supply the real front camera')
        visual_only = {'CAM_F0': images['CAM_F0']}
        ego_only = {key: ego_state[key] for key in ('position', 'heading', 'velocity', 'acceleration', 'command')
                    if key in ego_state}
        self.record_frame = int(frame_id)
        self.record_anchor = [*map(float, ego_only['position'][:2]), float(ego_only['heading'])]
        return super().prepare_input(visual_only, ego_only, {}, frame_id)

    def run_inference(self, model_input):
        rgb, history, status = checked_input(model_input)
        result = super().run_inference(model_input)
        self.record_observation = {'frame': self.record_frame, 'ego_anchor_world': self.record_anchor,
                                   'observation_sha256': observation_digest(rgb, history, status),
                                   'rgb_shape': list(rgb.shape)}
        return result

    def parse_output(self, model_output, ego_state):
        plan = np.asarray(model_output['trajectory'], dtype='<f4')
        if plan.shape != (8, 3) or not np.isfinite(plan).all():
            raise ValueError('Expected one finite 2 Hz plan in forward/left/yaw coordinates')
        parsed = super().parse_output({'trajectory': plan}, ego_state)
        row = {**self.record_observation, 'plan_sha256': hashlib.sha256(plan.tobytes()).hexdigest(),
               'waypoint_dt_s': self.get_waypoint_dt(), 'waypoints': len(plan)}
        with Path(os.environ['C4_NAVSAFE_ACTION_TRACE']).open('a') as target:
            target.write(json.dumps(row, allow_nan=False, sort_keys=True) + '\n')
        return parsed


@register_policy('c4_native_il')
class NativeIL(ObservedReCogDrive):
    arm = 'native-il'


@register_policy('c4_direct_actor')
class DirectActor(ObservedReCogDrive):
    arm = 'direct'


if __name__ == '__main__':
    runpy.run_module('navsafe.cli.eval_entry', run_name='__main__')
