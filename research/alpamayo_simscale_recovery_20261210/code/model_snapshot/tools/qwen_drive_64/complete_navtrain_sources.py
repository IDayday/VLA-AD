"""Complete103288 navtrain population and origin-preserving teacher lookup.

This data adapter launches no work. Future training must use a separately
selected/reviewed recipe; the old train-only loader is unchanged. Observations
and privileged target arrays are returned through separate methods.
"""
import json
from pathlib import Path
import sqlite3

import numpy as np

from tools.qwen_drive_64.bank_records import validate_record


OBSERVED_KEYS = ('token', 'images', 'ego_statuses', 'source_history_timestamps')


class CompleteNavtrainSources:
    def __init__(self, registry):
        self.registry_path = Path(registry)
        self.registry = json.loads(self.registry_path.read_text())
        if (self.registry.get('schema') != 'qwendrive64_complete_navtrain_teacher_registry_v1'
                or self.registry.get('state') != 'data_ready' or self.registry.get('population') != 103288
                or self.registry.get('origin_partition_counts') != {'train': 85109, 'validation': 18179}):
            raise ValueError('complete navtrain103288 teacher data has not passed its census')
        self.database = Path(self.registry['database'])
        summary = json.loads((self.database.parent / 'summary.json').read_text())
        if summary.get('status') != 'passed' or summary.get('full_export') is not True or summary.get('official_filter_parity') != 'passed' or summary.get('scene_count') != 103288:
            raise ValueError('complete official navtrain observation census differs')
        with sqlite3.connect(f'file:{self.database}?mode=ro', uri=True) as database:
            rows = list(database.execute("SELECT token,json_extract(payload,'$.partition'),json_extract(payload,'$.log_name') FROM scenes ORDER BY token"))
        self.tokens = [token for token, _, _ in rows]
        self.origins = {token: origin for token, origin, _ in rows}
        self.logs = {token: log for token, _, log in rows}
        counts = {origin: sum(value == origin for value in self.origins.values()) for origin in ('train', 'validation')}
        if len(rows) != len(self.origins) or counts != self.registry['origin_partition_counts'] or len(set(self.logs.values())) != 1192:
            raise ValueError('complete navtrain source origin/token/log membership differs')
        self.sources = {entry['origin_partition']: entry for entry in self.registry['sources']}
        if set(self.sources) != {'train', 'validation'}:
            raise ValueError('complete navtrain needs both teacher origins')

    def __len__(self):
        return len(self.tokens)

    def origin(self, token):
        if token not in self.origins:
            raise ValueError('token is not in complete official navtrain')
        return self.origins[token]

    def observations(self, token):
        self.origin(token)
        with sqlite3.connect(f'file:{self.database}?mode=ro', uri=True) as database:
            row = json.loads(database.execute('SELECT payload FROM scenes WHERE token=?', (token,)).fetchone()[0])
        if row['token'] != token or row['partition'] != self.origins[token]:
            raise ValueError('observation source identity differs')
        return {key: row[key] for key in OBSERVED_KEYS}

    def teacher_pool65(self, token):
        origin = self.origin(token); directory = Path(self.sources[origin]['scored65'])
        with np.load(directory / (token + '.npz'), allow_pickle=False) as record:
            validate_record(record, token, origin, 65, scored=True)
            return {key: record[key].copy() for key in record.files}

    def generator_positives(self, token):
        origin = self.origin(token); directory = Path(self.sources[origin]['positives'])
        with np.load(directory / (token + '.npz'), allow_pickle=False) as record:
            if str(record['token'].item()) != token or str(record['partition'].item()) != origin or not bool(record['independently_scored'].item()):
                raise ValueError('teacher positive origin/scoring identity differs')
            result = {key: record[key].copy() for key in record.files}
        mask = result['target_mask']; targets = result['targets']; weights = result['target_weights']
        if (targets.shape != (16, 8, 3) or mask.shape != (16,) or mask.dtype != np.bool_
                or weights.shape != (16,) or result['imitation_target_mask'].shape != (16,)
                or not np.isfinite(targets).all() or not np.isfinite(weights).all()
                or np.any(weights[mask] < .9 - 1e-6) or np.any(weights[mask] > 1 + 1e-6)
                or np.any(result['imitation_target_mask'] & ~mask)):
            raise ValueError('teacher positive arrays differ from the original quality contract')
        # Empty masks remain explicit records; no safe trajectory is invented
        # and no former-validation token is relabeled as source train.
        return result
