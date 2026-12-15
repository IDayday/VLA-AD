"""Observation-only spatial populations and reuse of the already sealed pilot grids."""

import hashlib
import json
from pathlib import Path

import numpy as np

from spatial_vlm_extract import read_rank
from spatial_vlm import observed_camera
from vlm_adapt_data import Panel
from vlm_extract import raw_log
from vlm_prefix import TASK, WEIGHT_SHA256


POPULATIONS = {'TRAIN': 85813, 'TUNE': 17475, 'TEST': 12146, 'NAVHARD': 5912}
REUSE = {'TRAIN': ('TRAIN-20k', 20000), 'TUNE': ('TUNE-dev', 1577)}
PILOT_CACHE = TASK / 'cache/spatial_vlm-v1'
CACHE_WORLD = 16
NAVHARD_CASES = Path('/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/NAVHARD_CASES.json')


def sha_bytes(content):
    return hashlib.sha256(content).hexdigest()


class ObservationPanel:
    """Use only the scene token, image pathname and the current sensor metadata."""

    def __init__(self, name, pilot=PILOT_CACHE):
        manifest = (TASK / 'cache/vlm-manifests' / f'{name}.json').read_bytes()
        self.manifest_sha256 = sha_bytes(manifest)
        data = json.loads(manifest)
        self.name = name
        self.rows = data['rows']
        self.tokens = [row['token'] for row in self.rows]
        self.position = {token: i for i, token in enumerate(self.tokens)}
        if data['split'] != name or len(self.position) != len(self.rows) or len(self.rows) != POPULATIONS[name]:
            raise ValueError(f'Unexpected observation manifest for {name}')
        prefix_root = TASK / 'cache/corpus-v1' / name
        receipt = (prefix_root / 'complete.json').read_bytes()
        prefix_receipt = json.loads(receipt)
        if (prefix_receipt['status'] != 'PASS' or prefix_receipt['split'] != name or
                list(np.load(prefix_root / 'tokens.npy', allow_pickle=False)) != self.tokens):
            raise ValueError('Existing language prefix has a different scene population')
        self.prefix_identity = {
            'root': str(prefix_root), 'receipt_sha256': sha_bytes(receipt),
            'source_index_sha256': prefix_receipt['source_index_sha256'],
            'published_fields': ['tokens.npy', 'prefix.npy', 'aux.npy'],
        }
        self.hard_cases_sha256 = None
        self.cases = None
        if name == 'NAVHARD':
            sealed = NAVHARD_CASES.read_bytes()
            self.hard_cases_sha256 = sha_bytes(sealed)
            if self.hard_cases_sha256 != data['source_sha256']:
                raise ValueError('NAVHARD camera records differ from the original observation manifest')
            self.cases = {item['token']: item for item in json.loads(sealed)['cases']}
            if set(self.tokens) != set(self.cases):
                raise ValueError('NAVHARD camera identities mismatch')
        self.pilot = pilot
        self.reused = {}
        self.reuse_identity = None
        if name in REUSE:
            self.reuse_name, total = REUSE[name]
            source = Panel(self.reuse_name)
            self.reuse_source = source
            base = self.pilot / self.reuse_name
            receipt = (base / 'PASS.json').read_bytes()
            summary = json.loads(receipt)
            if summary['status'] != 'PASS' or summary['world'] != CACHE_WORLD or summary['rows'] != total:
                raise ValueError('Pilot grid cache was not accepted')
            self.reuse_identity = {
                'panel': self.reuse_name, 'directory': str(base), 'panel_sha256': source.panel_sha256,
                'receipt_sha256': sha_bytes(receipt),
            }
            for rank in range(CACHE_WORLD):
                indices, _, _, _ = read_rank(base, source, rank, CACHE_WORLD)
                for offset, old in enumerate(indices):
                    full = self.position[source.tokens[old]]
                    if full in self.reused:
                        raise ValueError('Pilot cache contains duplicate observations')
                    self.reused[full] = (rank, offset)
            if len(self.reused) != total:
                raise ValueError('Pilot cache does not match declared rows')
        if self.cases is None:
            sort_keys = [(row['raw_path'], row['frame_index']) for row in self.rows]
        else:
            sort_keys = [(self.cases[row['token']].get('raw_path') or self.cases[row['token']]['source_metadata'],
                          row['index']) for row in self.rows]
        self.rank_rows = np.array_split(sorted(range(len(self.rows)), key=sort_keys.__getitem__), CACHE_WORLD)

    def missing(self, rank):
        return [int(i) for i in self.rank_rows[rank] if int(i) not in self.reused]

    def camera(self, i):
        row = self.rows[i]
        if self.cases is None:
            return observed_camera(row)
        case = self.cases[row['token']]
        image = Path(row['image'])
        if case['synthetic'] != row['synthetic'] or case['images'][0] != row['image']:
            raise ValueError('NAVHARD raw image differs from its observed camera case')
        if case['synthetic']:
            path = case['source_metadata']
            frames = raw_log(path)
            matches = [n for n, frame in enumerate(frames) if frame['token'] == row['token']]
            if len(matches) != 1:
                raise ValueError('NAVHARD synthetic frame has no unique camera calibration')
            index, = matches
        else:
            path = case['raw_path']
            index = case['frame_index']
        fields = {'token': row['token'], 'raw_path': path, 'frame_index': index, 'sensor_root': image.parents[2]}
        calibrated_image, calibration = observed_camera(fields)
        if image != calibrated_image:
            raise ValueError('Calibrated NAVHARD image is not the sealed front view')
        return image, calibration

    def identity(self, rank):
        new = self.missing(rank)
        return {'panel':self.name,'manifest_sha256':self.manifest_sha256,'prefix':self.prefix_identity,
                'pilot_cache':self.reuse_identity,'navhard_cases_sha256':self.hard_cases_sha256,
                'world':CACHE_WORLD,'rank':rank,'indices':new,'tokens':[self.tokens[i] for i in new],
                'weights_sha256':WEIGHT_SHA256}

    def plan(self):
        n = len(self.tokens)
        return {'name':self.name,'manifest_sha256':self.manifest_sha256,'count':n,
                'reused':len(self.reused),'extract':n-len(self.reused),'prefix':self.prefix_identity,
                'pilot_cache':self.reuse_identity}


def read_new_rank(root, source, rank):
    from spatial_vlm import CALIB_SIZE, CHANNELS, GRID

    path = root / f'rank-{rank:02d}'
    receipt = json.loads((path / 'PASS.json').read_text())
    identity = source.identity(rank)
    indices = identity['indices']
    if receipt['status'] != 'PASS' or receipt['identity'] != identity:
        raise ValueError(f'Unexpected cache identity at {path}')
    grid = np.load(path / 'grid.npy', mmap_mode='c', allow_pickle=False)
    calibration = np.load(path / 'calibration.npy', mmap_mode='c', allow_pickle=False)
    if (grid.shape != (len(indices), *GRID, CHANNELS) or grid.dtype != np.float16
            or calibration.shape != (len(indices), CALIB_SIZE) or calibration.dtype != np.float32):
        raise ValueError(f'Spatial observations have the wrong shape at {path}')
    return np.asarray(indices, dtype=np.int64), grid, calibration, receipt


class ObservationBank:
    """Keep each old grid in place and resolve all rows through the verified identities."""

    def __init__(self, root, panel):
        self.root = root
        self.source = ObservationPanel(panel)
        self.acceptance = json.loads((root / 'PASS.json').read_text())
        if (self.acceptance['status'] != 'PASS' or self.acceptance['plan'] != self.source.plan() or
                self.acceptance['contains_supervision'] is not False):
            raise ValueError('The full observation cache was not accepted')

    def read(self, indices):
        from spatial_vlm import CALIB_SIZE, CHANNELS, GRID

        if len(set(map(int, indices))) != len(indices) or any(i < 0 or i >= len(self.source.tokens) for i in indices):
            raise ValueError('Invalid requested observation rows')
        at = {int(i): j for j, i in enumerate(indices)}
        remaining = set(at)
        grid = np.empty((len(indices), *GRID, CHANNELS), dtype=np.float16)
        calibration = np.empty((len(indices), CALIB_SIZE), dtype=np.float32)
        pilot_requests = [[] for _ in range(CACHE_WORLD)]
        for i in indices:
            if int(i) in self.source.reused:
                rank, src = self.source.reused[int(i)]
                pilot_requests[rank].append((src, at[int(i)], int(i)))
        for rank in range(CACHE_WORLD):
            if pilot_requests[rank]:
                _, features, camera, _ = read_rank(self.source.pilot / self.source.reuse_name, self.source.reuse_source,
                                                   rank, CACHE_WORLD)
                old, dst, full = zip(*pilot_requests[rank], strict=True)
                grid[list(dst)], calibration[list(dst)] = features[list(old)], camera[list(old)]
                remaining.difference_update(full)
            present = self.source.missing(rank)
            local = [(j,at[i],i) for j,i in enumerate(present) if i in at]
            if local:
                _, features, camera, _ = read_new_rank(self.root, self.source, rank)
                old, dst, full = zip(*local, strict=True)
                grid[list(dst)], calibration[list(dst)] = features[list(old)], camera[list(old)]
                remaining.difference_update(full)
        if remaining:
            raise ValueError(f'Missing {len(remaining)} requested spatial observations')
        return grid, calibration
