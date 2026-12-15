"""Prepare immutable row identities and extract ReCogDrive prefixes by rank."""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import heapq
import json
import os
from pathlib import Path
import pickle
import shutil
import tempfile
import time

import numpy as np

from vlm_prefix import (
    AUX_SIZE, FEATURE_ROWS, FEATURE_VERSION, HIDDEN_SIZE, STATE_KEYS,
    WEIGHT_SHA256, WEIGHTS, ReCogDrivePrefix, configure_runtime, relative_poses,
)

NAV = Path('/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources')
SPLITS = ('TRAIN', 'TUNE', 'TEST', 'NAVHARD')
ROLL_FUTURE = 8
SOURCES = {'road': NAV / 'DATA.json', 'hard': NAV / 'NAVHARD_CASES.json'}


def read_json(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(8 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n').encode()


def checked_document(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json_bytes(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as temp:
        temp.write(content)
    tmp = Path(temp.name)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f'Existing manifest has different input identities: {path}')
    finally:
        tmp.unlink()
    return digest(content)


def prepare(output):
    raw = read_json(SOURCES['road'])
    hard = read_json(SOURCES['hard'])
    source_hashes = {key: file_digest(path) for key, path in SOURCES.items()}
    seen = set()
    split_info = {}
    for split in SPLITS:
        if split == 'NAVHARD':
            rows = [{key: case[key] for key in ('token', 'log_name', 'index', 'synthetic', 'raw_states', 'history_frame_tokens')}
                    | {'image': case['images'][0]} for case in hard['cases']]
            group_tokens = [token for current, previous, pairs in hard['mapping']
                            for token in (current, previous, *(v for pair in pairs for v in pair))]
            if set(group_tokens) != {row['token'] for row in rows}:
                raise ValueError('NAVHARD manifest does not match the full official mapping')
        else:
            rows = [{key: raw['rows'][i][key] for key in ('token', 'log_name', 'session', 'global_index', 'raw_path', 'frame_index', 'sensor_root')}
                    for i in raw['indices'][split]]
            for index, row in zip(raw['indices'][split], rows, strict=True):
                if index != row['global_index']:
                    raise ValueError(f'Invalid global index for {row["token"]}')
        tokens = {row['token'] for row in rows}
        if len(tokens) != len(rows):
            raise ValueError(f'Duplicate tokens in {split}')
        if split != 'NAVHARD' and seen & tokens:
            raise ValueError(f'Duplicate tokens across TRAIN, TUNE and TEST in {split}')
        for row in rows:
            row['split'] = split
        manifest = {'split': split, 'rows': rows, 'source_sha256': source_hashes['hard' if split == 'NAVHARD' else 'road']}
        checksum = checked_document(output / f'{split}.json', manifest)
        split_info[split] = {'count': len(rows), 'sha256': checksum, 'logs': len({row['log_name'] for row in rows})}
        if split != 'NAVHARD':
            seen.update(tokens)
    train_sessions = {raw['rows'][i]['session'] for i in raw['indices']['TRAIN']}
    tune_sessions = {raw['rows'][i]['session'] for i in raw['indices']['TUNE']}
    test_sessions = {raw['rows'][i]['session'] for i in raw['indices']['TEST']}
    summary = {'sources': {key: str(path) for key, path in SOURCES.items()}, 'source_sha256': source_hashes,
               'splits': split_info, 'train_tune_session_overlap': len(train_sessions & tune_sessions),
               'train_test_session_overlap': len(train_sessions & test_sessions),
               'tune_test_session_overlap': len(tune_sessions & test_sessions),
               'navhard_groups': len(hard['mapping']), 'navhard_original': hard['original'],
               'navhard_synthetic': hard['synthetic']}
    checked_document(output / 'MANIFESTS.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


@lru_cache(maxsize=8)
def raw_log(path):
    with Path(path).open('rb') as src:
        return pickle.load(src)


def policy_inputs(row):
    """Return the only values allowed to reach the VLM."""
    if row['split'] == 'NAVHARD':
        if row['history_frame_tokens'][-1] != row['token']:
            raise ValueError(f'Invalid NAVHARD history for {row["token"]}')
        return row['image'], row['raw_states']
    frames = raw_log(row['raw_path'])
    current = row['frame_index']
    if current < 3 or frames[current]['token'] != row['token']:
        raise ValueError(f'Invalid current frame for {row["token"]}')
    states = [{key: frame[key] for key in STATE_KEYS} for frame in frames[current-3:current+1]]
    image = Path(row['sensor_root']) / frames[current]['cams']['CAM_F0']['data_path']
    return image, states


def training_label(row):
    """Read the official future trajectory as a separately stored target."""
    if row['split'] not in ('TRAIN', 'TUNE'):
        raise ValueError('Training labels are exported only for TRAIN and TUNE')
    frames = raw_log(row['raw_path'])
    current = row['frame_index']
    window = frames[current:current+ROLL_FUTURE+1]
    if len(window) != ROLL_FUTURE+1:
        raise ValueError(f'Incomplete future trajectory for {row["token"]}')
    return relative_poses(window, 0)[1:]


def shard_identity(split, manifest_hash, world, chunk_size, rank, rows, indices, labels, pipeline_sha256):
    return {'split': split, 'manifest_sha256': manifest_hash, 'rank': rank, 'world': world,
            'chunk_size': chunk_size, 'indices': list(indices), 'tokens': [rows[i]['token'] for i in indices],
            'log_ids': [rows[i]['log_name'] for i in indices], 'labels': labels, 'version': FEATURE_VERSION,
            'weight_sha256': WEIGHT_SHA256, 'pipeline_sha256': pipeline_sha256}


def distribute_rows(rows, limit, world):
    """Assign complete logs to ranks so they can be decoded once per run."""
    groups = defaultdict(list)
    for i, row in enumerate(rows[:limit]):
        groups[row.get('raw_path', row['log_name'])].append(i)
    rank_rows = [[] for _ in range(world)]
    loads = [(0, rank) for rank in range(world)]
    for key in sorted(groups, key=lambda key: (-len(groups[key]), key)):
        size, rank = heapq.heappop(loads)
        group = groups[key]
        rank_rows[rank].extend(sorted(group, key=lambda i: rows[i].get('frame_index', i)))
        heapq.heappush(loads, (size+len(group), rank))
    return rank_rows


def write_shard(destination, identity, features, aux, labels=None):
    temp = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.', dir=destination.parent))
    try:
        np.save(temp / 'prefix.npy', features, allow_pickle=False)
        np.save(temp / 'aux.npy', aux, allow_pickle=False)
        if labels is not None:
            np.save(temp / 'labels.npy', labels, allow_pickle=False)
        (temp / 'SHARD.json').write_bytes(json_bytes(identity))
        try:
            temp.rename(destination)
        except OSError:
            if not destination.is_dir() or read_json(destination / 'SHARD.json') != identity:
                raise
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def extract(manifest_path, output, split, device, rank, world, chunk_size, limit=None):
    import torch

    if not 0 <= rank < world or chunk_size < 1 or (limit is not None and limit < 1):
        raise ValueError('Invalid rank, world size, chunk size or limit')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest_data = manifest_path.read_bytes()
    manifest_hash = digest(manifest_data)
    manifest = json.loads(manifest_data)
    if manifest['split'] != split:
        raise ValueError(f'Manifest split does not match {split}')
    rows = manifest['rows']
    selected = distribute_rows(rows, min(len(rows), limit or len(rows)), world)[rank]
    pipeline_sha256 = {name: file_digest(Path(__file__).with_name(name)) for name in ('vlm_prefix.py', 'vlm_extract.py')}
    identity = {'manifest_sha256': manifest_hash, 'world': world, 'chunk_size': chunk_size, 'limit': limit,
                'version': FEATURE_VERSION, 'weights': str(WEIGHTS), 'weight_sha256': WEIGHT_SHA256,
                'pipeline_sha256': pipeline_sha256, 'split': split, 'torch': str(torch.__version__)}
    checked_document(output / 'FEATURES.json', identity)
    labels_enabled = split in ('TRAIN', 'TUNE')
    rank_dir = output / f'rank-{rank:04d}'
    rank_dir.mkdir(exist_ok=True)
    model = None
    start = time.perf_counter()
    pieces = []
    for offset in range(0, len(selected), chunk_size):
        indices = selected[offset:offset+chunk_size]
        folder = rank_dir / f'chunk-{offset // chunk_size:05d}'
        proof = shard_identity(split, manifest_hash, world, chunk_size, rank, rows, indices, labels_enabled, pipeline_sha256)
        if folder.exists():
            if read_json(folder / 'SHARD.json') != proof:
                raise ValueError(f'Existing shard has a different feature identity: {folder}')
        else:
            if model is None:
                model = ReCogDrivePrefix(device)
            features = np.empty((len(indices), FEATURE_ROWS, HIDDEN_SIZE), np.float16)
            aux = np.empty((len(indices), AUX_SIZE), np.float32)
            labels = np.empty((len(indices), ROLL_FUTURE, 3), np.float32) if labels_enabled else None
            for local_index, idx in enumerate(indices):
                row = rows[idx]
                image, states = policy_inputs(row)
                result = model.encode(image, states)
                features[local_index] = result['prefix']
                aux[local_index] = result['aux']
                if labels is not None:
                    labels[local_index] = training_label(row)
            if not np.isfinite(features).all() or not np.isfinite(aux).all() or (labels is not None and not np.isfinite(labels).all()):
                raise ValueError(f'Nonfinite output in {folder}')
            write_shard(folder, proof, features, aux, labels)
        pieces.append(str(folder.relative_to(output)))
        print(f'{split} rank={rank} committed={min(offset+len(indices), len(selected))}/{len(selected)} elapsed={time.perf_counter()-start:.1f}s', flush=True)
    checked_document(rank_dir / 'RANK.json', {'rank': rank, 'rows': len(selected), 'shards': pieces, 'identity': identity})


def verify(output, manifest_path, *, allow_partial=False):
    identity = read_json(output / 'FEATURES.json')
    manifest_data = manifest_path.read_bytes()
    if digest(manifest_data) != identity['manifest_sha256']:
        raise ValueError('Feature and verification manifests differ')
    if identity['limit'] is not None and not allow_partial:
        raise ValueError('A limited feature smoke is not a complete population')
    rows = json.loads(manifest_data)['rows']
    limit = min(len(rows), identity['limit'] or len(rows))
    assigned = distribute_rows(rows, limit, identity['world'])
    index_to_row = {}
    token_to_row = {}
    shape_fields = {'prefix': ((FEATURE_ROWS, HIDDEN_SIZE), np.float16), 'aux': ((AUX_SIZE,), np.float32)}
    if identity['split'] in ('TRAIN', 'TUNE'):
        shape_fields['labels'] = ((ROLL_FUTURE, 3), np.float32)
    for rank in range(identity['world']):
        rank_path = output / f'rank-{rank:04d}' / 'RANK.json'
        rank_receipt = read_json(rank_path)
        if rank_receipt['rank'] != rank or rank_receipt['identity'] != identity:
            raise ValueError(f'Unexpected rank identity: {rank_path}')
        found = 0
        expected_rows = assigned[rank]
        for relative in rank_receipt['shards']:
            directory = output / relative
            shard = read_json(directory / 'SHARD.json')
            expected_chunk = expected_rows[found:found+identity['chunk_size']]
            expected = shard_identity(identity['split'], identity['manifest_sha256'], identity['world'], identity['chunk_size'],
                                      rank, rows, expected_chunk, 'labels' in shape_fields, identity['pipeline_sha256'])
            if expected != shard:
                raise ValueError(f'Unexpected chunk identity: {directory}')
            for key, (sample_shape, dtype) in shape_fields.items():
                array = np.load(directory / f'{key}.npy', mmap_mode='r', allow_pickle=False)
                if array.shape != (len(shard['indices']), *sample_shape) or array.dtype != dtype:
                    raise ValueError(f'Unexpected shape or dtype for {directory / key}')
            for local_index, index in enumerate(shard['indices']):
                token = rows[index]['token']
                if index in index_to_row or token in token_to_row or not 0 <= index < limit:
                    raise ValueError(f'Unexpected or duplicated index {index} token {token}: {directory}')
                row = {'shard': relative, 'offset': local_index, 'index': index, 'token': token,
                       'log_id': rows[index]['log_name'], 'split': identity['split']}
                index_to_row[index] = row
                token_to_row[token] = row
                found += 1
        if found != rank_receipt['rows']:
            raise ValueError(f'Wrong number of rows in {rank_path}')
    if len(index_to_row) != limit:
        raise ValueError(f'Missing {limit-len(index_to_row)} rows from {output}')
    result = {'status': 'PASS', 'rows': [index_to_row[i] for i in range(limit)], 'identity': identity}
    checked_document(output / 'INDEX.json', result)
    print(f'{identity["split"]}: verified {limit} unique tokens across {identity["world"]} ranks', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='command', required=True)
    prepare_parser = subs.add_parser('prepare')
    prepare_parser.add_argument('--output', type=Path, required=True)
    for command in ('extract', 'verify'):
        sub = subs.add_parser(command)
        sub.add_argument('--manifest', type=Path, required=True)
        sub.add_argument('--output', type=Path, required=True)
        if command == 'extract':
            sub.add_argument('--split', choices=SPLITS, required=True)
            sub.add_argument('--rank', type=int, default=0)
            sub.add_argument('--world', type=int, default=1)
            sub.add_argument('--chunk-size', type=int, default=128)
            sub.add_argument('--device', default='cuda:0')
            sub.add_argument('--limit', type=int)
        else:
            sub.add_argument('--allow-partial', action='store_true')
    args = p.parse_args()
    if args.command == 'prepare':
        prepare(args.output)
    elif args.command == 'extract':
        configure_runtime(args.output / f'rank-{args.rank:04d}' / 'runtime')
        extract(args.manifest, args.output, args.split, args.device, args.rank, args.world, args.chunk_size, args.limit)
    elif args.command == 'verify':
        verify(args.output, args.manifest, allow_partial=args.allow_partial)


if __name__ == '__main__':
    main()
