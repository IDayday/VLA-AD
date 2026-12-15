"""Receive real PPU-rendered camera frames and return one frozen G2 action."""
import argparse
from bisect import bisect_right
from collections import deque
import json
import os
import sys
from time import perf_counter
import traceback

import numpy as np
from PIL import Image
import torch

from policy import ARMS, G2, auxiliary, fingerprint


SLOTS = {0: 'CAM_L0', 1: 'CAM_F0', 2: 'CAM_R0', 3: 'CAM_L2', 5: 'CAM_R2', 6: 'FRONT_TELE'}
FRONT_OFFSETS = (-2_000_000, -1_000_000, -500_000, -100_000, 0)
OTHER_OFFSETS = (-1_000_000, -100_000, 0)
EGO_TIMES = np.arange(-1_900_000, 1, 100_000)
COMMANDS = ('Turn left', 'Continue straight', 'Turn right', 'Continue straight')


def crop_tele(image, calibration):
    height, width = image.shape[:2]
    fx, cx, cy = calibration
    w = round(2 * fx * np.tan(np.deg2rad(15)))
    h = round(w * height / width)
    if not (0 < w <= width and 0 < h <= height):
        raise ValueError('Invalid calibrated front-tele field of view')
    left = max(0, min(width-w, round(cx-w/2)))
    top = max(0, min(height-h, round(cy-h/2)))
    return np.asarray(Image.fromarray(image[top:top+h, left:left+w]).resize((width, height), Image.Resampling.BILINEAR))


class History:
    def __init__(self):
        from navsim_data import resample

        self.resample = resample
        self.entries = deque(maxlen=8)
        self.padded = None

    def prepare(self, item):
        t0 = int(item['frame']) * 100_000
        pose = np.array([*item['position'], item['heading']], dtype=np.float64)
        images = {name: np.load(path, allow_pickle=False) for name, path in item['images'].items()}
        images['FRONT_TELE'] = crop_tele(images['CAM_F0'], item['front_calibration'])
        if not self.entries:
            padded = pose.copy()
            yaw = pose[2]
            padded[:2] -= 2 * item['motion'][0] * np.array([np.cos(yaw), np.sin(yaw)])
            self.padded = (t0 - 2_000_000, padded)
        if self.entries and t0 <= self.entries[-1][0]:
            raise ValueError('Nonmonotonic NavSafe planning capture')
        self.entries.append((t0, pose, images))
        stamps = [row[0] for row in self.entries]
        captures, ids, capture_times = [], [], []
        for slot, name in SLOTS.items():
            offsets = FRONT_OFFSETS if slot in (1, 6) else OTHER_OFFSETS
            for offset in offsets:
                index = max(0, bisect_right(stamps, t0 + offset) - 1)
                captured, _, images = self.entries[index]
                captures.append(images[name])
                capture_times.append(captured)
                ids.append(slot)
        past = [row[1] for row in self.entries]
        if stamps[0] > t0 - 2_000_000 and self.padded[0] < stamps[0]:
            stamps = [self.padded[0], *stamps]
            past = [self.padded[1], *past]
        xyh = np.asarray(past) - pose
        c, s = np.cos(pose[2]), np.sin(pose[2])
        xyh[:, :2] = xyh[:, :2] @ np.array([[c, -s], [s, c]])
        xyh[:, 2] = np.arctan2(np.sin(xyh[:, 2]), np.cos(xyh[:, 2]))
        xyz, rot = self.resample(np.asarray(stamps) - t0, xyh, EGO_TIMES)
        idx = [4, 9, 14, 19]
        matrices = rot[0, idx].numpy()
        planar = np.column_stack((xyz[0, idx, :2].numpy(), np.arctan2(matrices[:, 1, 0], matrices[:, 0, 0])))
        state = auxiliary(planar, item['command'], item['motion'])
        sample = {'image_frames': torch.from_numpy(np.stack(captures)).permute(0, 3, 1, 2)[:, None],
                  'camera_indices': torch.tensor(ids), 'absolute_timestamps': torch.tensor(capture_times),
                  'nav_text': [COMMANDS[item['command']]], 'ego_history_xyz': xyz, 'ego_history_rot': rot}
        return sample, t0, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=ARMS)
    args = parser.parse_args()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    torch.set_num_threads(1)
    model = G2(args.arm, check_causal=os.environ.get('EDGE_NAVSAFE_ENGINEERING') == '1')
    history = History()
    print('READY', file=protocol)
    for i, line in enumerate(sys.stdin):
        try:
            start = perf_counter()
            item = json.loads(line)
            sample, t0, aux = history.prepare(item)
            action, observation, slot = model.predict(sample, t0, aux, i, capture=item['frame'] <= 8)
            result = {'trajectory': action.tolist(), 'plan_sha256': fingerprint(action), 'selected_slot': slot,
                      'frame': item['frame'], 'seed': 0, 'observation': observation, 'elapsed_s': perf_counter()-start}
        except Exception as exc:
            result = {'error': str(exc), 'traceback': traceback.format_exc()}
        print(json.dumps(result, separators=(',', ':'), allow_nan=False), file=protocol)


if __name__ == '__main__':
    main()
