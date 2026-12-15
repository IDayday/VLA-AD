"""Read verified frozen VLM features with independent supervision access."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from vlm_prefix import FEATURE_VERSION, WEIGHT_SHA256


class VLMFeatureStore:
    def __init__(self, directory, *, allow_partial=False, open_shards=16):
        self.directory = Path(directory)
        index = json.loads((self.directory / 'INDEX.json').read_text())
        self.identity = index['identity']
        if index['status'] != 'PASS' or self.identity['version'] != FEATURE_VERSION:
            raise ValueError(f'Unexpected feature format in {self.directory}')
        if self.identity['weight_sha256'] != WEIGHT_SHA256:
            raise ValueError(f'Unexpected driving VLM weights in {self.directory}')
        if self.identity['limit'] is not None and not allow_partial:
            raise ValueError(f'{self.directory} contains only a feature smoke')
        self.split = self.identity['split']
        self.rows = index['rows']
        self.tokens = tuple(row['token'] for row in self.rows)
        self.token_to_row = {row['token']: row for row in self.rows}
        self._mmap = lru_cache(maxsize=open_shards)(self._open)

    def _open(self, name, field):
        return np.load(self.directory / name / f'{field}.npy', mmap_mode='r', allow_pickle=False)

    def __getstate__(self):
        state = vars(self).copy()
        state['_maxsize'] = self._mmap.cache_parameters()['maxsize']
        del state['_mmap']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._mmap = lru_cache(maxsize=state['_maxsize'])(self._open)

    def __len__(self):
        return len(self.rows)

    def _read(self, row, field):
        array = self._mmap(row['shard'], field)
        return np.array(array[row['offset']], copy=True)

    def _row(self, key):
        return self.token_to_row[key] if isinstance(key, str) else self.rows[key]

    def __getitem__(self, key):
        row = self._row(key)
        return {name: row[name] for name in ('token', 'log_id', 'split')} | {
            'prefix': self._read(row, 'prefix'), 'aux': self._read(row, 'aux')
        }

    def label(self, key):
        if self.split not in ('TRAIN', 'TUNE'):
            raise ValueError(f'Training targets were never exported for {self.split}')
        return self._read(self._row(key), 'labels')


class VLMTrainingDataset:
    """Returns the observed feature dictionary and the future target separately."""
    def __init__(self, directory, **kwargs):
        self.store = VLMFeatureStore(directory, **kwargs)
        if self.store.split not in ('TRAIN', 'TUNE'):
            raise ValueError('Supervised feature datasets are restricted to TRAIN and TUNE')

    def __len__(self):
        return len(self.store)

    def __getitem__(self, index):
        return self.store[index], self.store.label(index)
