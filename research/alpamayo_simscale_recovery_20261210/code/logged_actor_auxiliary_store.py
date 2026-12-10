"""Strict training-only loader for audited recorded-actor distance targets."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch


class LoggedActorAuxiliaryStore:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        manifest = json.loads((self.root / 'manifest.json').read_text())
        receipt = json.loads((self.root / 'full_integrity_receipt.json').read_text())
        if (manifest.get('state') != 'passed' or receipt.get('state') != 'passed'
                or manifest.get('schema') != 'logged_actor_center_distance_v1'
                or manifest.get('limit_per_split') != 0):
            raise ValueError('audited full auxiliary target bank is required')
        self.records = {(x['split'], x['token']): x for x in manifest['records']}
        if len(self.records) != len(manifest['records']):
            raise ValueError('duplicate auxiliary identity')
        self.sha = receipt['label_file_sha256']
        if len(self.sha) != len(self.records) or {t for _, t in self.records} != set(self.sha):
            raise ValueError('target integrity receipt coverage differs')

    def load(self, split, token, candidate_sha256):
        """Return targets/mask; caller must never add them to model inputs."""
        if split not in ('train', 'dev'):
            raise ValueError('auxiliary labels are restricted to real train/dev')
        entry = self.records.get((split, token))
        if entry is None or entry['candidate_sha256'] != candidate_sha256:
            raise ValueError('unknown state, split, or candidate hash')
        path = Path(entry['label_path'])
        if path != self.root / split / (token + '.npz'):
            raise ValueError('auxiliary path outside bank')
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.sha[token]:
            raise ValueError('auxiliary label file changed since audit')
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            if (str(z['token'].item()) != token or str(z['split'].item()) != split
                    or str(z['source_log'].item()) != entry['source_log']
                    or str(z['candidate_sha256'].item()) != candidate_sha256
                    or list(z['classes']) != ['pedestrian', 'bicycle', 'vehicle']):
                raise ValueError('auxiliary label provenance mismatch')
            distance = z['distance_m'].copy()
            valid = z['valid'].copy()
            counts = z['actor_counts'].copy()
        if (distance.shape != (64, 8, 3) or distance.dtype != np.float32
                or valid.shape != (8, 3) or valid.dtype != bool or counts.shape != (8, 3)
                or not np.isfinite(distance).all() or (distance < 0).any()
                or not np.array_equal(valid, counts > 0)
                or (distance[~np.broadcast_to(valid, distance.shape)] != 0).any()):
            raise ValueError('malformed auxiliary values or unknown mask')
        return torch.from_numpy(distance), torch.from_numpy(valid)
