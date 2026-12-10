"""Observed calibration and fixed-G corridor-mask production, no checksums."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import signal
import time

import numpy as np
from PIL import Image

from tools.qwen_drive_64.candidate_visual_geometry import FIELDS, POLICY, corridor_block_mask
from tools.qwen_drive_64.recovery import write_json


CAMERAS = ('CAM_F0', 'CAM_L0', 'CAM_R0')


class CalibrationStore:
    def __init__(self, root, writable=False):
        self.root = Path(root); metadata = json.loads((self.root / 'calibrations.json').read_text())
        self.tokens = metadata['tokens']; self.indices = {token: index for index, token in enumerate(self.tokens)}
        mode = 'r+' if writable else 'r'
        self.arrays = {key: np.load(self.root / (key + '.npy'), mmap_mode=mode) for key in FIELDS}
        self.ready = np.load(self.root / 'ready.npy', mmap_mode=mode)

    def available(self, token):
        index = self.indices.get(token)
        return index is not None and bool(self.ready[index])

    def get(self, token):
        index = self.indices[token]
        if not self.ready[index]: raise RuntimeError('observed calibration is still being produced: ' + token)
        return {key: np.asarray(value[index]) for key, value in self.arrays.items()}

    def close(self):
        for value in (*self.arrays.values(), self.ready): value._mmap.close()


class CandidateMaskStore:
    def __init__(self, root, writable=False):
        self.root = Path(root); metadata = json.loads((self.root / 'candidate_masks.json').read_text())
        if metadata['policy'] != POLICY: raise ValueError('candidate visual reading policy differs')
        self.tokens = metadata['tokens']; self.indices = {token: index for index, token in enumerate(self.tokens)}
        mode = 'r+' if writable else 'r'
        self.masks = np.load(self.root / 'packed_masks.npy', mmap_mode=mode)
        self.ready = np.load(self.root / 'ready.npy', mmap_mode=mode)

    def batch(self, tokens):
        indices = [self.indices[token] for token in tokens]
        if not self.ready[indices].all(): raise RuntimeError('candidate masks are still being produced')
        return np.unpackbits(self.masks[indices], axis=-1, count=1152).astype(np.bool_)

    def close(self):
        self.masks._mmap.close(); self.ready._mmap.close()


def import_navhard_calibrations(args):
    """Reuse current-camera metadata already exported with all NavHard inputs."""
    source = json.loads(args.work.read_text())
    rows = source['records']; tokens = sorted(row['stage'] + '__' + row['token'] for row in rows)
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / 'calibrations.json').is_file():
        for key, shape in FIELDS.items():
            value = np.lib.format.open_memmap(args.out / (key + '.npy'), mode='w+', dtype=np.float64,
                                             shape=(len(tokens), *shape))
            value.flush(); del value
        ready = np.lib.format.open_memmap(args.out / 'ready.npy', mode='w+', dtype=np.bool_, shape=(len(tokens),))
        ready[:] = False; ready.flush(); del ready
        write_json(args.out / 'calibrations.json', dict(tokens=tokens, observed_current_camera_only=True,
                   source=str(args.work), fields={key: list(shape) for key, shape in FIELDS.items()}))
    store = CalibrationStore(args.out, writable=True); start = time.monotonic(); pending = []
    report = dict(state='running', expected=len(rows), completed=0, resumed_rows=0, optimizer_updates=0,
                  stages={}, source='existing_observed_camera_export_no_new_render')
    write_json(args.report, report)
    try:
        for row in rows:
            token = row['stage'] + '__' + row['token']; index = store.indices[token]
            if store.ready[index]: report['resumed_rows'] += 1
            else:
                cameras = [row['cameras'][name.lower()] for name in CAMERAS]
                values = {key: np.stack([np.asarray(camera[key], dtype=np.float64) for camera in cameras])
                          for key in ('intrinsics', 'sensor2lidar_rotation', 'sensor2lidar_translation', 'distortion')}
                # NAVSIM's exported Camera dictionaries use the ego basis;
                # their historical sensor2lidar field names are retained.
                values.update(lidar2ego=np.eye(4), original_image_hw=np.asarray(
                    [camera['image_shape'][:2] for camera in cameras], dtype=np.float64))
                for key, value in values.items(): store.arrays[key][index] = value
                pending.append(index)
            report['completed'] += 1
            report['stages'][row['stage']] = report['stages'].get(row['stage'], 0) + 1
            if report['completed'] % 256 == 0 or report['completed'] == len(rows):
                if pending:
                    for value in store.arrays.values(): value.flush()
                    store.ready[pending] = True; store.ready.flush(); pending.clear()
                report['wall_seconds'] = time.monotonic() - start; write_json(args.report, report)
        report['state'] = 'passed'
    except BaseException as error:
        report.update(state='failed', error=repr(error)); raise
    finally:
        store.close(); report['wall_seconds'] = time.monotonic() - start; write_json(args.report, report)


def initialize(args):
    work = json.loads(args.work.read_text()); tokens = sorted(entry['token'] for entry in work)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.operation == 'initialize-calibrations':
        path = args.out / 'calibrations.json'
        if path.exists(): raise FileExistsError('retain the existing calibration store')
        for key, shape in FIELDS.items():
            value = np.lib.format.open_memmap(args.out / (key + '.npy'), mode='w+', dtype=np.float64,
                                             shape=(len(tokens), *shape))
            value.flush(); del value
        metadata = dict(tokens=tokens, fields={key: list(shape) for key, shape in FIELDS.items()},
                        observed_current_camera_only=True, optimizer_updates=0)
    else:
        path = args.out / 'candidate_masks.json'
        if path.exists(): raise FileExistsError('retain the existing fixed-G candidate masks')
        value = np.lib.format.open_memmap(args.out / 'packed_masks.npy', mode='w+', dtype=np.uint8,
                                         shape=(len(tokens), 64, 144))
        value.flush(); del value
        metadata = dict(tokens=tokens, policy=POLICY, candidate_count=64,
                        generator_checkpoint=str(args.generator_checkpoint), optimizer_updates=0)
    ready = np.lib.format.open_memmap(args.out / 'ready.npy', mode='w+', dtype=np.bool_, shape=(len(tokens),))
    ready[:] = False; ready.flush(); del ready
    write_json(path, metadata)


def calibration_from_frame(frame, current_images):
    cameras = [frame['cams'][name] for name in CAMERAS]
    sizes = []
    for name in CAMERAS:
        with Image.open(current_images[name]) as image: sizes.append([image.height, image.width])
    return dict(intrinsics=np.stack([np.asarray(camera['cam_intrinsic'], dtype=np.float64) for camera in cameras]),
                sensor2lidar_rotation=np.stack([np.asarray(camera['sensor2lidar_rotation'], dtype=np.float64) for camera in cameras]),
                sensor2lidar_translation=np.stack([np.asarray(camera['sensor2lidar_translation'], dtype=np.float64) for camera in cameras]),
                distortion=np.stack([np.asarray(camera['distortion'], dtype=np.float64) for camera in cameras]),
                lidar2ego=np.asarray(frame['lidar2ego'], dtype=np.float64),
                original_image_hw=np.asarray(sizes, dtype=np.float64))


def build(args):
    requested = {'stop': False}
    def stop(number, frame): requested['stop'] = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    work = json.loads(args.work.read_text()); start = time.monotonic()
    report = dict(state='running', completed=0, expected=0, optimizer_updates=0,
                  observed_only=True, resumed_rows=0, policy=POLICY)
    write_json(args.report, report)
    output = None; calibrations = None
    try:
        if args.operation == 'build-calibrations':
            output = CalibrationStore(args.out, writable=True)
            grouped = defaultdict(list)
            for entry in work: grouped[entry['log_path']].append(entry)
            logs = sorted(grouped)[args.shard_index::args.shard_count]
            report['expected'] = sum(len(grouped[log]) for log in logs)
            for log in logs:
                if requested['stop'] or (args.out / 'STOP').exists(): break
                todo = [entry for entry in grouped[log] if not output.available(entry['token'])]
                frames = None
                for entry in grouped[log]:
                    index = output.indices[entry['token']]
                    if output.ready[index]: report['resumed_rows'] += 1
                    else:
                        old = args.reuse_calibrations / (entry['token'] + '.npz') if args.reuse_calibrations else None
                        if old is not None and old.is_file():
                            with np.load(old, allow_pickle=False) as record:
                                values = {key: record[key] for key in FIELDS}
                        else:
                            if frames is None:
                                with Path(log).open('rb') as stream: frames = pickle.load(stream)
                            frame = frames[entry['start_frame'] + 3]
                            if frame['token'] != entry['token']:
                                raise ValueError('current observation locator does not identify its camera frame')
                            values = calibration_from_frame(frame, entry['current_images'])
                        for key, value in values.items(): output.arrays[key][index] = value
                    report['completed'] += 1
                if todo:
                    for value in output.arrays.values(): value.flush()
                    output.ready[[output.indices[entry['token']] for entry in todo]] = True
                    output.ready.flush()
                report['wall_seconds'] = time.monotonic() - start; write_json(args.report, report)
            else:
                report['state'] = 'passed'
        else:
            output = CandidateMaskStore(args.out, writable=True); calibrations = CalibrationStore(args.calibrations)
            bank = json.loads((args.student_bank / 'manifest.json').read_text())['sources']
            selected = work[args.shard_index::args.shard_count]; report['expected'] = len(selected)
            for entry in selected:
                if requested['stop'] or (args.out / 'STOP').exists(): break
                token = entry['token']; index = output.indices[token]
                if output.ready[index]: report['resumed_rows'] += 1
                else:
                    waiting = time.monotonic()
                    while not calibrations.available(token):
                        if requested['stop'] or (args.out / 'STOP').exists(): break
                        if time.monotonic() - waiting > 7200: raise TimeoutError('observed calibration producer did not reach ' + token)
                        time.sleep(2)
                    if requested['stop'] or (args.out / 'STOP').exists(): break
                    source = Path(bank[entry['partition']]['scored']) / (token + '.npz')
                    with np.load(source, allow_pickle=False) as record: trajectories = record['candidate_trajectories']
                    mask = corridor_block_mask(trajectories, calibrations.get(token))
                    output.masks[index] = np.packbits(mask, axis=-1)
                    row_bytes = 64 * 144
                    beginning = output.masks.offset + index * row_bytes
                    start_page = beginning // 4096 * 4096
                    output.masks._mmap.flush(start_page, beginning + row_bytes - start_page)
                    output.ready[index] = True; output.ready.flush()
                report['completed'] += 1
                if report['completed'] == 1 or report['completed'] % 32 == 0:
                    report['wall_seconds'] = time.monotonic() - start; write_json(args.report, report)
            else:
                report['state'] = 'passed'
        if report['state'] == 'running': report['state'] = 'stopped_at_scene_boundary'
    except BaseException as error:
        report.update(state='failed', error=repr(error)); raise
    finally:
        if output is not None: output.close()
        if calibrations is not None: calibrations.close()
        report['wall_seconds'] = time.monotonic() - start; write_json(args.report, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('initialize-calibrations', 'initialize-masks', 'build-calibrations', 'build-masks',
                                              'import-navhard-calibrations'))
    for key in ('work', 'out'): parser.add_argument('--' + key, type=Path, required=True)
    for key in ('report', 'calibrations', 'reuse-calibrations', 'student-bank', 'generator-checkpoint'):
        parser.add_argument('--' + key, type=Path)
    parser.add_argument('--shard-index', type=int, default=0); parser.add_argument('--shard-count', type=int, default=1)
    args = parser.parse_args()
    if args.operation == 'import-navhard-calibrations':
        if args.report is None: raise ValueError('NavHard calibration import needs its result report')
        import_navhard_calibrations(args)
    elif args.operation.startswith('initialize'): initialize(args)
    else:
        if args.report is None or not 0 <= args.shard_index < args.shard_count: raise ValueError('a valid production shard/report is required')
        build(args)


if __name__ == '__main__': main()
