"""Keep all sparse adaptation observations and supervision inside NAVTRAIN."""

from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from vlm_extract import policy_inputs
from vlm_prefix import TASK


PANELS = {
    'TRAIN': ('TRAIN', 85813, None),
    'TRAIN-20k': ('TRAIN', 20000, TASK / 'cache/clean_bank/TRAIN-20k.json'),
    'TRAIN-4k': ('TRAIN', 4000, TASK / 'cache/clean_bank/TRAIN-4k.json'),
    'TUNE-dev': ('TUNE', 1577, TASK / 'evidence/native/tune-panels/dev.json'),
}


class Panel:
    def __init__(self, name):
        self.split, count, source = PANELS[name]
        manifest = TASK / 'cache/vlm-manifests' / f'{self.split}.json'
        raw = manifest.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        archive = json.loads(raw)
        if archive['split'] != self.split:
            raise ValueError('Manifest split does not match adaptation panel')
        by_token = {row['token']: row for row in archive['rows']}
        panel = source.read_bytes() if source else None
        self.tokens = json.loads(panel)['tokens'] if source else list(by_token)
        self.panel_sha256 = hashlib.sha256(panel or raw).hexdigest()
        if len(self.tokens) != count or len(set(self.tokens)) != count:
            raise ValueError(f'Unexpected coverage for {name}')
        self.rows = [by_token[token] for token in self.tokens]
        self.root = TASK / 'cache/corpus-v1' / self.split
        metadata = json.loads((self.root / 'complete.json').read_text())
        if metadata['status'] != 'PASS' or metadata['split'] != self.split or not metadata['labels']:
            raise ValueError('Original action-head training corpus is unavailable')
        self.label_identity = metadata['source_index_sha256']
        # Before any label tensor is read, map only the explicitly allowed tokens.
        lookup = {token: i for i, token in enumerate(np.load(self.root / 'tokens.npy', allow_pickle=False))}
        self.target_indices = np.asarray([lookup[token] for token in self.tokens], np.int64)

    def local_rows(self, world, rank):
        order = sorted(range(len(self.rows)),
                       key=lambda i: (self.rows[i]['raw_path'], self.rows[i]['frame_index']))
        return np.array_split(order, world)[rank]

    def supervision(self, index):
        indices = self.target_indices[index]
        return tuple(np.load(self.root / f'{field}.npy', mmap_mode='r', allow_pickle=False)[indices]
                     for field in ('labels', 'metrics'))

    def baseline_features(self, index):
        indices = self.target_indices[index]
        return tuple(np.load(self.root / f'{field}.npy', mmap_mode='r', allow_pickle=False)[indices]
                     for field in ('prefix', 'aux'))

    def inputs(self, index):
        return policy_inputs(self.rows[index])


def batch_to_device(batch, device):
    return {key: torch.from_numpy(value).to(device) for key, value in batch.items()}
