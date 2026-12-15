"""NavSafe sensor adapter for the unmodified Alpamayo 2 Edge checkpoint."""

import io
import json
import os
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from navsafe.policy import SensorPolicy, register_policy


# Virtual pinhole views expressed in the renderer's x-forward, y-left rig.
# Camera indices and sample ages match the NVIDIA driving input profile.
RIG = {
    0: (0.40, 0.55, 90, 120),
    1: (0.80, 0.00, 0, 120),
    2: (0.40, -0.55, -90, 120),
    3: (0.40, 0.55, 145, 70),
    5: (0.40, -0.55, -145, 70),
    6: (0.80, 0.00, 0, 30),
}
AGES = {idx: (20, 10, 5, 1, 0) if idx in (1, 6) else (10, 1, 0) for idx in RIG}
COMMANDS = {0: 'Turn left.', 1: 'Turn right.', 2: 'Continue straight.', 3: 'Follow the lane.'}


@register_policy('alpamayo2_edge')
class Alpamayo2EdgeAdapter(SensorPolicy):
    def __init__(self, checkpoint_path, config_path=None, **kwargs):
        super().__init__(checkpoint_path, config_path, **kwargs)
        self.cameras = {
            f'EDGE_{idx}': dict(x=x, y=y, z=1.60, yaw=yaw, fov=fov, width=576, height=324)
            for idx, (x, y, yaw, fov) in RIG.items()
        }
        self.poses = {}
        self.images = {key: {} for key in self.cameras}
        self.first_images = {}
        self.first_pose = None
        self.audit = Path(os.environ['NAVSAFE_OUT']) / 'edge-inference.jsonl'

    def load_model(self):
        self.address = '\0' + os.environ['TRACE_EDGE_SOCKET']
        if self.checkpoint_path != os.environ['TRACE_EDGE_CHECKPOINT']:
            raise ValueError('NavSafe is configured for a different Edge checkpoint')

    def supports_warmup_inference(self):
        return False

    def get_camera_configs(self):
        return self.cameras

    def observation_cameras(self, frame, takeover, replan_rate):
        return {
            f'EDGE_{idx}': self.cameras[f'EDGE_{idx}'] for idx, ages in AGES.items()
            if frame == 0 or any(
                frame + age >= takeover and (frame + age - takeover) % replan_rate == 0
                for age in ages
            )
        }

    def observe_step(self, frame, images, ego_state):
        if frame == 0:
            self.poses.clear()
            for history in self.images.values():
                history.clear()
            self.first_images.clear()
        pose = (np.asarray(ego_state['position'], dtype=np.float64).copy(), float(ego_state['heading']))
        if frame == 0:
            self.first_pose = pose
        self.poses[frame] = pose
        self.poses.pop(frame - 20, None)
        for name, history in self.images.items():
            history.pop(frame - 21, None)
            if name not in images:
                continue
            image = images[name]
            if image.shape != (324, 576, 3) or image.dtype != np.uint8 or not image.any():
                raise RuntimeError(f'Frame {frame}: invalid rendered camera {name}: {image.shape}/{image.dtype}')
            # NavSafe returns BGR. NVIDIA's input processor consumes RGB.
            rgb = np.ascontiguousarray(image[..., ::-1])
            history[frame] = rgb
            if frame == 0:
                self.first_images[name] = rgb

    def prepare_input(self, images, ego_state, scenario_data, frame_id):
        history_frames = range(frame_id - 19, frame_id + 1)
        poses = [self.first_pose if frame < 0 else self.poses[frame] for frame in history_frames]
        xyz, yaw = map(np.asarray, zip(*poses, strict=True))
        rotation = Rotation.from_euler('z', yaw[:, None])
        inverse = rotation[-1].inv()
        images, indices, timestamps = [], [], []
        for idx, ages in AGES.items():
            key = f'EDGE_{idx}'
            for age in ages:
                frame = frame_id - age
                images.append(self.first_images[key] if frame < 0 else self.images[key][frame])
                indices.append(idx)
                timestamps.append((frame + 20) * 100_000)
        if os.environ.get('TRACE_EDGE_CAPTURE_FIRST') == '1' and not self.audit.exists():
            from PIL import Image

            canvas = Image.new('RGB', (576 * 3, 324 * 2))
            for index, key in enumerate(self.cameras):
                canvas.paste(Image.fromarray(self.images[key][frame_id]),
                             (576 * (index % 3), 324 * (index // 3)))
            canvas.save(self.audit.parent / 'edge-rig-first.jpg', quality=90)
        return {
            'image_frames': np.stack(images).transpose(0, 3, 1, 2)[:, None].copy(),
            'camera_indices': np.asarray(indices, dtype=np.int64),
            'absolute_timestamps': np.asarray(timestamps, dtype=np.int64),
            'ego_history_xyz': inverse.apply(xyz - xyz[-1]).astype(np.float32)[None, None],
            'ego_history_rot': (inverse * rotation).as_matrix().astype(np.float32)[None, None],
            'nav_text': np.asarray(COMMANDS.get(ego_state['command'], COMMANDS[3])),
            'seed': np.asarray(int(os.environ['TRACE_EDGE_SEED']) + frame_id, dtype=np.int64),
            'frame': np.asarray(frame_id, dtype=np.int64),
            'camera_padded': np.asarray(sum(frame_id < age for ages in AGES.values() for age in ages)),
        }

    def run_inference(self, model_input):
        binary = io.BytesIO()
        np.savez(binary, **model_input)
        with Client(self.address, family='AF_UNIX') as client:
            client.send_bytes(binary.getbuffer())
            result = json.loads(client.recv_bytes())
        if 'error' in result:
            raise RuntimeError(result['error'])
        with self.audit.open('a') as file:
            file.write(json.dumps({key: value for key, value in result.items() if key != 'trajectory'}) + '\n')
        return result

    def parse_output(self, model_output, ego_state):
        xy = np.asarray(model_output['trajectory'], dtype=np.float32)
        if xy.shape != (64, 2) or not np.isfinite(xy).all():
            raise RuntimeError('Expected 64 finite 10 Hz Edge waypoints')
        return {'trajectory': xy[:, [1, 0]], 'reasoning': model_output['reasoning']}

    def get_waypoint_dt(self):
        return 0.1

    def get_trajectory_time_horizon(self):
        return 6.4
