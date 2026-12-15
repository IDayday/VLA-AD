"""Read full scenario identities from a scored feature block's original input manifest."""
import hashlib
import json

import numpy as np


def verify_cached_keys(cached, full):
    cached = np.asarray(cached)
    full = np.asarray(full, dtype=str)
    if cached.ndim != 1 or cached.dtype.kind not in 'SU' or cached.shape != full.shape:
        raise ValueError('Unexpected serialized scene identities')
    stored = cached.astype(str)
    if np.array_equal(stored, full):
        return
    width = cached.dtype.itemsize // (4 if cached.dtype.kind == 'U' else 1)
    if (width!=16 or any(len(x) not in (16,17) for x in full) or len(set(stored))!=len(stored)
            or not np.array_equal(stored,np.asarray([x[:16] for x in full]))):
        raise ValueError('The stored scene IDs cannot be reconstructed from their original input rows')


def block_keys(folder, entry):
    manifest = folder.with_name(folder.name+'.json')
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry['sha256']:
        raise ValueError(f'Changed source scene manifest {manifest}')
    rows = json.loads(raw)
    keys = np.asarray([row['token'] for row in rows],dtype=str)
    indices = np.load(folder/'index.npy',allow_pickle=False)
    if (len(rows)!=entry['count'] or len(set(keys))!=len(rows)
            or not np.array_equal(indices,[row['index'] for row in rows])):
        raise ValueError(f'Changed feature row alignment {folder}')
    verify_cached_keys(np.load(folder/'token.npy',allow_pickle=False),keys)
    return indices, keys
