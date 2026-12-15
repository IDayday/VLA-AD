"""Load Qwen-Drive native-width observations and optional development labels."""

from functools import lru_cache
from pathlib import Path

from qdrive_prefix import HIDDEN_SIZE, VERSION
from qdrive_prefix_inputs import WEIGHT_SHA256, load
from vlm_loader import VLMFeatureStore


class QDriveFeatureStore(VLMFeatureStore):
    def __init__(self, directory, *, allow_partial=False, open_shards=16):
        self.directory=Path(directory)
        index=load(self.directory/'INDEX.json')
        self.identity=index['identity']
        if (index['status']!='PASS' or self.identity['version']!=VERSION or
            self.identity['weight_sha256']!=WEIGHT_SHA256 or self.identity['width']!=HIDDEN_SIZE):
            raise ValueError('Expected verified released native Qwen-Drive prefix width')
        if self.identity['limit'] is not None and not allow_partial:
            raise ValueError('This directory contains only a small smoke')
        self.split=self.identity['split']
        self.rows=index['rows']
        self.tokens=tuple(row['token'] for row in self.rows)
        self.token_to_row={row['token']:row for row in self.rows}
        if len(self.token_to_row)!=len(self.tokens):
            raise ValueError('Duplicated frozen Qwen-Drive token')
        self._mmap=lru_cache(maxsize=open_shards)(self._open)

    def details(self,key):
        row=self._row(key)
        return {name:self._read(row,name) for name in ('history','velocity','acceleration','ego_status',
                                                      'navigation','image_grid_thw','prompt_sizes')}
