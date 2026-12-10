"""Resumable fixed-shape frozen vision memory, without checksums or replay."""
import argparse
import json
import os
from pathlib import Path
import signal
import sqlite3
import time

import numpy as np
import torch

from tools.qwen_drive_64.recovery import write_json


SHAPE = (1152, 2560)
SPEC = 'qwendrive35_frozen_visual_merger_current3cam16x24_bf16_v1'


def initialize(work, root):
    entries = json.loads(work.read_text())
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'vision_tokens.json').exists():
        raise FileExistsError('retain the prepared vision memory; build resumes by completed rows')
    needed = len(entries) * int(np.prod(SHAPE)) * 2
    disk = os.statvfs(root)
    if disk.f_bavail * disk.f_frsize < needed + 64 * 1024**3:
        raise OSError('insufficient local storage for visual memory and64GiB reserve')
    with (root / 'tokens.uint16').open('xb') as stream:
        stream.truncate(needed)
    ready = np.lib.format.open_memmap(root / 'ready.npy', mode='w+', dtype=np.bool_, shape=(len(entries),))
    ready[:] = False; ready.flush(); del ready
    write_json(root / 'vision_tokens.json', dict(feature_spec=SPEC, shape=list(SHAPE),
               tokens=[entry['token'] for entry in entries], work=str(work.resolve()),
               rows=len(entries), storage='BF16 bits in uint16 row-major memory map',
               bytes=needed, SHA_or_replay_checks=False))


class VisionTokenCache:
    def __init__(self, root, writable=False):
        self.root = Path(root)
        metadata = json.loads((self.root / 'vision_tokens.json').read_text())
        if metadata['feature_spec'] != SPEC or tuple(metadata['shape']) != SHAPE:
            raise ValueError('visual cache feature source/layout differs')
        self.tokens = metadata['tokens']; self.indices = {token: i for i, token in enumerate(self.tokens)}
        mode = 'r+' if writable else 'r'
        self.array = np.memmap(self.root / 'tokens.uint16', dtype=np.uint16, mode=mode,
                               shape=(len(self.tokens), *SHAPE))
        self.ready = np.load(self.root / 'ready.npy', mmap_mode=mode)

    def available(self, token):
        index = self.indices.get(token)
        return index is not None and bool(self.ready[index])

    def batch(self, tokens, device):
        indices = [self.indices[token] for token in tokens]
        if not self.ready[indices].all():
            raise RuntimeError('requested visual observation is still being produced')
        values = torch.from_numpy(self.array[indices]).view(torch.bfloat16)
        return values.to(device, non_blocking=True)

    def close(self):
        self.array._mmap.close(); self.ready._mmap.close()


class VisionScorerScenes:
    def __init__(self, base, root, candidate_masks=None, history_features=None):
        self.base = base; self.tokens = base.tokens
        self.visual = VisionTokenCache(root)
        self.candidate_masks = None
        self.history = None
        if history_features:
            from tools.qwen_drive_64.history_visual_features import HistoryFeatureStore
            self.history = HistoryFeatureStore(history_features)
        if candidate_masks:
            from tools.qwen_drive_64.candidate_visual_cache import CandidateMaskStore
            self.candidate_masks = CandidateMaskStore(candidate_masks)

    def __len__(self):
        return len(self.tokens)

    def batch(self, indices, device):
        result = self.base.batch(indices, device)
        result['dense_prefix'] = self.visual.batch([self.tokens[i] for i in indices], device)
        if self.history is not None:
            result.update(self.history.batch([self.tokens[i] for i in indices],device))
        if self.candidate_masks is not None:
            result['path_mask'] = torch.from_numpy(self.candidate_masks.batch(
                [self.tokens[i] for i in indices])).to(device, non_blocking=True)
        return result

    def close(self):
        self.visual.close(); self.base.close()
        if self.history is not None: self.history.close()
        if self.candidate_masks is not None: self.candidate_masks.close()


def build(args):
    from tools.qwen_drive_64.vision_tower_features import FrozenCurrentVision
    cache = VisionTokenCache(args.out, writable=True)
    entries = json.loads(args.work.read_text())
    indices = range(args.shard_index, len(entries), args.shard_count)
    requested = {'stop': False}
    def stop(number, frame): requested['stop'] = True
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
    report = dict(state='running', expected=len(indices), completed=0, new_rows=0,
                  resumed_rows=0, optimizer_updates=0, feature_spec=SPEC)
    start = time.monotonic(); write_json(args.report, report)
    connections = {}; encoder = None
    try:
        for index in indices:
            if requested['stop'] or (args.out / 'STOP').exists():
                report['state'] = 'stopped_at_scene_boundary'; break
            if cache.ready[index]:
                report['resumed_rows'] += 1
            else:
                if report['completed'] % 64 == 0:
                    disk = os.statvfs(args.out)
                    if disk.f_bavail * disk.f_frsize < 64 * 1024**3 + int(np.prod(SHAPE)) * 2:
                        raise OSError('visual memory storage reserve reached')
                entry = entries[index]; database = entry['database']
                if database not in connections:
                    connections[database] = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
                record = connections[database].execute('SELECT payload FROM scenes WHERE token=?', (entry['token'],)).fetchone()
                if record is None:
                    raise KeyError('observed scene missing: ' + entry['token'])
                row = json.loads(record[0])
                observed = {key: row[key] for key in
                            ('token', 'images', 'ego_statuses', 'source_history_timestamps') if key in row}
                if encoder is None:
                    encoder = FrozenCurrentVision()
                features = encoder(observed)
                cache.array[index] = features.view(torch.uint16).numpy()
                row_bytes = int(np.prod(SHAPE)) * 2
                # Each row is page-aligned. Commit its data before readiness.
                cache.array._mmap.flush(index * row_bytes, row_bytes)
                cache.ready[index] = True; cache.ready.flush()
                report['new_rows'] += 1
            report['completed'] += 1
            if report['completed'] == 1 or report['completed'] % 16 == 0:
                report['wall_seconds'] = time.monotonic() - start
                write_json(args.report, report)
        else:
            report['state'] = 'passed'
    except BaseException as error:
        report.update(state='failed', error=repr(error)); raise
    finally:
        for connection in connections.values(): connection.close()
        cache.close(); report['wall_seconds'] = time.monotonic() - start
        write_json(args.report, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('initialize', 'build'))
    parser.add_argument('--work', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--shard-index', type=int, default=0); parser.add_argument('--shard-count', type=int, default=1)
    args = parser.parse_args(); torch.set_num_threads(2)
    if args.operation == 'initialize':
        initialize(args.work, args.out)
    else:
        if not 0 <= args.shard_index < args.shard_count or args.report is None:
            raise ValueError('visual cache builder needs a valid shard and report')
        build(args)


if __name__ == '__main__':
    main()
