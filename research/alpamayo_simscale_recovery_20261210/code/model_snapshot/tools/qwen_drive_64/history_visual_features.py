"""Frozen previous-frame vision and observed ego motion; no future inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import signal
import sqlite3
import time

import numpy as np
import torch

from tools.qwen_drive_64.prefix import scene_from_record
from tools.qwen_drive_64.recovery import atomic_torch_save, write_json
from tools.qwen_drive_64.vision_tower_features import FrozenCurrentVision, pool_visual_tokens


HISTORY_SPEC = 'qwendrive35_frozen_visual_merger_previous3cam8x12_native_historybudget_bf16_v1'
HISTORY_SHAPE = (288, 2560)


def observed_history_motion(row):
    previous = np.asarray(row['ego_statuses'][-2]['ego_pose'], dtype=np.float64)
    current = np.asarray(row['ego_statuses'][-1]['ego_pose'], dtype=np.float64)
    c, s = np.cos(current[2]), np.sin(current[2])
    offset = (previous[:2]-current[:2]) @ np.array([[c, -s], [s, c]])
    angle = previous[2]-current[2]
    times = row.get('source_history_timestamps', [-1500000, -1000000, -500000, 0])
    elapsed = float(times[-1]-times[-2])/1e6
    if elapsed < 0:
        raise ValueError('previous observation cannot have a future timestamp')
    return torch.tensor([offset[0]/10., offset[1]/10., np.sin(angle), np.cos(angle), elapsed/1.5], dtype=torch.float32)


class FrozenPreviousVision(FrozenCurrentVision):
    @torch.inference_mode()
    def __call__(self, row):
        scene = scene_from_record(row)
        patches, grids = [], []
        for frames in scene.views.values():
            # Use the released processor's historical-image budget, without
            # processing the other nine images or running the language model.
            value, (height, width) = self.processor._patchify(frames[-2], self.config.history_image_pixels)
            patches.append(value); grids.append((1, height, width))
        grids = torch.tensor(grids, dtype=torch.long, device=self.device)
        pixels = torch.cat(patches).to(device=self.device, dtype=self.visual.dtype)
        output = self.visual(pixels, grid_thw=grids, return_dict=True)
        return dict(history_prefix=pool_visual_tokens(output.pooler_output, grids,
                       self.config.image_spatial_merge_size, (0, 1, 2), (8, 12)),
                    history_motion=observed_history_motion(row))


def load_history_feature(token, root):
    return torch.load(Path(root)/(token+'.pt'), map_location='cpu', weights_only=False)


class HistoryFeatureStore:
    def __init__(self, root, workers=4):
        self.root = Path(root); self.io = ThreadPoolExecutor(max_workers=workers)

    def batch(self, tokens, device):
        rows = list(self.io.map(lambda token: load_history_feature(token, self.root), tokens))
        return {key:torch.stack([row[key] for row in rows]).to(device, non_blocking=True)
                for key in ('history_prefix', 'history_motion')}

    def close(self):
        self.io.shutdown(wait=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ('work', 'out', 'report'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--shard-index', type=int, required=True)
    parser.add_argument('--shard-count', type=int, required=True)
    parser.add_argument('--stop-file', type=Path)
    args = parser.parse_args(); entries = json.loads(args.work.read_text())[args.shard_index::args.shard_count]
    args.out.mkdir(parents=True, exist_ok=True); requested = {'stop':False}
    def stop(number, frame): requested['stop'] = True
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
    report = dict(state='running', expected=len(entries), completed=0, produced=0, resumed=0,
                  optimizer_updates=0, feature_spec=HISTORY_SPEC, future_inputs=False)
    started = time.monotonic(); write_json(args.report, report); connections = {}; encoder = None
    try:
        torch.set_num_threads(2)
        for entry in entries:
            if requested['stop'] or (args.stop_file and args.stop_file.exists()):
                report['state'] = 'stopped_at_scene_boundary'; break
            token = entry['token']; target = args.out/(token+'.pt')
            if target.is_file():
                report['resumed'] += 1
            else:
                database = entry['database']
                if database not in connections:
                    connections[database] = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
                packet = connections[database].execute('SELECT payload FROM scenes WHERE token=?', (token,)).fetchone()
                if packet is None: raise KeyError('observed scene missing: '+token)
                row = json.loads(packet[0]); observed = {key:row[key] for key in
                        ('token','images','ego_statuses','source_history_timestamps') if key in row}
                if encoder is None: encoder = FrozenPreviousVision()
                features = encoder(observed)
                atomic_torch_save(dict(token=token, feature_spec=HISTORY_SPEC,
                                       source_time_index=2, **features), target)
                report['produced'] += 1
            report['completed'] += 1
            if report['completed'] == 1 or report['completed'] % 32 == 0:
                report['seconds'] = time.monotonic()-started; write_json(args.report, report)
        else:
            report['state'] = 'passed'
    except BaseException as error:
        report.update(state='failed', error=repr(error)); raise
    finally:
        report['seconds'] = time.monotonic()-started; write_json(args.report, report)
        for connection in connections.values(): connection.close()


if __name__ == '__main__':
    main()
