"""Bind raw TRAIN images to identical static action menus for online supervision."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_metric_data import embed
from features_data import TASK
from features_pack import sha
from matched_data import eligible_actions
from qwen_isolated_final import staged, store
from score_pack import PackedDriveSuprim, label_proxy
from score_v1_pack import ARCHIVE_HASH, METRICS


CONTRACT = TASK/'research/online-levels-scaling.md'
RUNTIME = TASK/'runtime'
CATALOG = RUNTIME/'lora_vlm_catalog_train'
V1 = TASK/'results/dawam-v1-pack'
V2 = TASK/'results/drivesuprim-pack'


def menu(local, token, k):
    seed = int.from_bytes(hashlib.sha256(f'c4-online-levels-1|{token}'.encode('ascii')).digest()[:8], 'big')
    rng = np.random.Generator(np.random.PCG64(seed))
    inside = rng.choice(local, 64, replace=False)
    skipped = np.sort(inside)
    compressed = rng.choice(k - len(inside), 64, replace=False)
    outside = compressed + np.searchsorted(skipped - np.arange(len(inside)), compressed, side='right')
    if not np.array_equal(np.setdiff1d(np.arange(k), inside, assume_unique=True)[compressed], outside):
        raise ArithmeticError('Global actions were not sampled without replacement from the complement')
    return np.r_[inside,outside].astype(np.int32)


def main(smoke):
    target = RUNTIME/('lora_vlm_online_levels_inputs_gate' if smoke else 'lora_vlm_online_levels_inputs')
    catalog = json.loads((CATALOG/'complete.json').read_bytes())
    if catalog['engineering'] or (catalog['catalog_scenes'],catalog['full_train_sessions']) != (85813,130):
        raise ValueError('Expected the complete registered TRAIN observation catalog')
    for filename, expected in catalog['catalog_hashes'].items():
        if sha(CATALOG/filename) != expected:
            raise ValueError(f'Invalid TRAIN catalog file {filename}')
    with np.load(CATALOG/'index.npz', allow_pickle=False) as index:
        rows = np.array([0,28604,57209,85812], dtype=np.int64) if smoke else np.arange(85813,dtype=np.int64)
        tokens, indices, aux = [index[key][rows].copy() for key in ('tokens','indices','aux')]
    reference = RUNTIME/'corpus-raw/TRAIN'
    all_tokens = np.load(reference/'token.npy', allow_pickle=False)
    by_token = {str(t):i for i,t in enumerate(all_tokens)}
    original = np.array([by_token[str(t)] for t in tokens], dtype=np.int64)
    gt = np.load(CATALOG/'TRAIN-gt.npy',mmap_mode='r',allow_pickle=False)[rows].copy()
    if len(np.unique(tokens)) != len(rows) or len(by_token) != 85813:
        raise ValueError('Unexpected raw TRAIN identity count')
    for name, expected in [('index',indices),('aux',aux),('gt',gt)]:
        if not np.array_equal(np.load(reference/f'{name}.npy',mmap_mode='r',allow_pickle=False)[original], expected):
            raise ValueError(f'Raw images and original single-plan supervision differ in {name}')
    v2 = PackedDriveSuprim(V2)
    v1_receipt = json.loads((V1/'complete.json').read_bytes())
    if (v1_receipt['archive_sha256'] != ARCHIVE_HASH or tuple(v1_receipt['metric_names']) != METRICS
            or v1_receipt['v2_index_sha256'] != sha(V2/'tokens.npy')
            or sha(V1/'tokens.npy') != sha(V2/'tokens.npy')
            or v1_receipt['vocabulary_sha256'] != v2.protocol['vocabulary_sha256']):
        raise ValueError('Public releases do not share the registered actions and token roster')
    positions = np.array([v2.by_token[str(t)] for t in tokens])
    if positions.min() < 0 or positions.max() >= 85813 or not np.array_equal(v2.tokens[positions], tokens):
        raise ValueError('A held-out token entered the online training menu')
    bank = np.ascontiguousarray(v2.poses_2hz,dtype=np.float32)
    neighbors = eligible_actions(aux,bank,256)
    ids = np.stack([menu(n,str(t),len(bank)) for n,t in zip(neighbors,tokens,strict=True)])
    if ids.shape != (len(rows),128) or (np.diff(np.sort(ids,axis=1),axis=1) == 0).any():
        raise ValueError('Repeated action in an online training menu')
    scores = np.empty(ids.shape, dtype=np.float32)
    labels1 = np.load(V1/'TRAIN.npy',mmap_mode='r',allow_pickle=False)
    if not smoke and sha(V1/'TRAIN.npy') != v1_receipt['files_sha256']['TRAIN.npy']:
        raise ValueError('The released v1 TRAIN array has changed')
    blocks, block_hashes = positions // v2.block_size, {}
    for i in np.unique(blocks):
        name = f'TRAIN.{int(i):06d}'
        path = V2/'blocks'/f'{name}.npy'
        block_hashes[name] = sha(path)
        if block_hashes[name] != v2.block_receipts[name]['data_sha256']:
            raise ValueError(f'Changed TRAIN labels in {path}')
        here = np.flatnonzero(blocks == i)
        v = v2._block('TRAIN',int(i))[(positions[here]%v2.block_size)[:,None],ids[here]].astype(np.float32)
        first = labels1[positions[here,None], ids[here],METRICS.index('score')].astype(np.float32)
        scores[here] = .5*(first+label_proxy(v))
    teacher = np.empty(len(rows), dtype=np.int16)
    features = embed(bank)
    for start in range(0,len(rows),512):
        ix = slice(start,start+512)
        distance = np.linalg.norm(features[ids[ix]]-embed(gt[ix])[:,None],axis=2)
        adjusted = scores[ix]-.045*distance
        by_id = np.argsort(ids[ix],axis=1)
        best = np.take_along_axis(adjusted,by_id,axis=1).argmax(axis=1)
        teacher[ix] = np.take_along_axis(by_id,best[:,None],axis=1)[:,0]
    if not (np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)) and gt.dtype == np.float32):
        raise ValueError('Unexpected online supervision values or units')
    with staged(target) as tmp:
        arrays = dict(rows=rows,tokens=tokens,ids=ids,q=scores,teacher_slot=teacher,bank=bank,gt=gt)
        for name,array in arrays.items():
            np.save(tmp/f'{name}.npy',array,allow_pickle=False)
        files = {f'{name}.npy':sha(tmp/f'{name}.npy') for name in arrays}
        store(tmp/'complete.json',{'status':'COMPLETE_TRAIN_ONLY_ONLINE_MENUS','rows':len(rows),'engineering':smoke,
            'catalog':{'root':str(CATALOG),'receipt_sha256':sha(CATALOG/'complete.json')},'files':files,
            'contract_sha256':sha(CONTRACT),'source_sha256':sha(Path(__file__)),
            'v1_train_declared_sha256':v1_receipt['files_sha256']['TRAIN.npy'],'v1_full_sha_verified':not smoke,
            'v2_blocks':block_hashes,'vocab_sha256':v2.protocol['vocabulary_sha256'],'opened_score_splits':['TRAIN']})
    print(target, len(rows), files['ids.npy'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args().smoke)
