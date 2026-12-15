"""Verify the TRAIN identity delivered by the native Qwen observation merge."""
import argparse
import json
from pathlib import Path

import numpy as np

from features_pack import sha
from qwen_native_features import LAYOUT


def verify(root, reference, engineering):
    receipt = root / 'complete.json'
    info = json.loads(receipt.read_bytes())
    if (info['format'] != LAYOUT or info['split'] != 'TRAIN' or info['engineering'] != engineering
            or info['is_full'] == engineering or info['shape'] != [64, 2560]):
        raise ValueError('Unexpected native TRAIN corpus profile')
    ids = np.load(root / 'index.npy', allow_pickle=False)
    tokens = np.load(root / 'token.npy', allow_pickle=False)
    parent_ids = np.load(reference / 'index.npy', allow_pickle=False)
    parent_tokens = np.load(reference / 'token.npy', allow_pickle=False)
    in_child = np.isin(parent_ids, ids)
    if (info['rows'] != len(ids) or len(np.unique(ids)) != len(ids)
            or not np.array_equal(parent_tokens[in_child], tokens)
            or not np.array_equal(parent_ids[in_child], ids)
            or (not engineering and len(ids) != 85813)):
        raise ValueError('Native and reference TRAIN identities disagree')
    for name in ('index.npy', 'token.npy'):
        if sha(root / name) != info['files'][name]:
            raise ValueError(f'TRAIN receipt digest mismatch for {name}')
    observations = np.load(root / 'z.npy', mmap_mode='r', allow_pickle=False)
    if observations.shape != (len(ids), 64, 2560) or observations.dtype != np.uint16:
        raise ValueError('Unexpected stored BF16 observation array')
    print(json.dumps({'split':'TRAIN', 'rows':len(ids), 'engineering':engineering,
                      'corpus_receipt_sha256':sha(receipt), 'token_sha256':info['token_sha256'],
                      'source_observation_sha256':info['files']['z.npy']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    runtime = Path(__file__).resolve().parents[1] / 'runtime'
    root = 'qwen_native_tiles_dsw_corpus' if args.smoke else 'qwen_native_tiles_corpus'
    verify(runtime/root/'TRAIN', runtime/'corpus-raw/TRAIN', args.smoke)
