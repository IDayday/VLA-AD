"""Replay both official scorers to verify DSW inference and CPU concurrency."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from full_navtest import RUN, MANIFEST, PRED, read
from prepare import write_json
from score_probe import SCORER

BOX = RUN / 'concurrency-check'
SETTINGS = None
SCORE_CASE = None


def init(version):
    global SETTINGS, SCORE_CASE
    sys.path.insert(0, str(SCORER))
    from score import runtime, scoring, score_case
    runtime(version)
    cache = RUN / f'cache-v{version}'
    os.environ.update(NUMBA_CACHE_DIR=str(cache / 'numba'), MPLCONFIGDIR=str(cache / 'mpl'), NAVSIM_EXP_ROOT=str(cache))
    SETTINGS, SCORE_CASE = scoring(version), score_case


def score_one(version, pair):
    case, prediction = pair
    return SCORE_CASE(version, case, prediction, SETTINGS)[0]


def frames(version, records):
    from aggregate import official_v2
    frame = pd.DataFrame(records)
    return frame if version == 1 else official_v2(frame)[0]


def equal_scores(version, a, b):
    from aggregate import V1_FIELDS, V2_FIELDS
    first = frames(version, a).set_index('token').sort_index()
    other = frames(version, b).set_index('token').sort_index()
    if not first.index.equals(other.index):
        raise ValueError('Scorer compared different tokens')
    fields = ('score', *(V1_FIELDS if version == 1 else V2_FIELDS))
    x, y = first[list(fields)].to_numpy(), other[list(fields)].to_numpy()
    same = bool(np.array_equal(x, y, equal_nan=True))
    difference = np.abs(x-y)
    return {'exact': same, 'scenes': len(first), 'max_abs_metric_error': float(np.nanmax(difference)),
            'score_reference': float(first.score.mean() * 100), 'score_candidate': float(other.score.mean() * 100)}


def test_processes(version, workers):
    cases = read(MANIFEST)[:64]
    predictions = [read(PRED / f"{case['token']}.json") for case in cases]
    pairs = list(zip(cases, predictions, strict=True))
    scorer = partial(score_one, version)
    scorer(pairs[0])
    tick = time.monotonic()
    serial = list(map(scorer, pairs))
    serial_time = time.monotonic() - tick
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(scorer, pairs[:workers]))
        tick = time.monotonic()
        pooled = list(pool.map(scorer, pairs, chunksize=4))
        pooled_time = time.monotonic() - tick
    receipt = {'version': version, 'serial_seconds': serial_time, 'parallel_seconds': pooled_time,
               'workers': workers, 'parity': equal_scores(version, serial, pooled)}
    write_json(BOX / f'cpu-workers-v{version}-n{workers}.json', receipt)
    print(receipt, flush=True)


def test_inference(version):
    cases = {case['token']: case for case in read(BOX / 'cohort.json')}
    reference = {r['token']: r for r in read(BOX / 'serial.json')}
    receipt = {}
    for path in (BOX / 'prefetch.json', BOX / 'batch2.json'):
        if not path.is_file():
            continue
        predictions = read(path)
        a, b = [], []
        for item in predictions:
            token = item['token']
            a.append(score_one(version, (cases[token], reference[token])))
            b.append(score_one(version, (cases[token], item)))
        receipt[path.stem] = equal_scores(version, a, b)
    write_json(BOX / f'inference-score-parity-v{version}.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('workers', 'inference'))
    parser.add_argument('version', type=int, choices=(1, 2))
    parser.add_argument('--workers', type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    BOX.mkdir(exist_ok=True)
    init(args.version)
    if args.action == 'workers':
        test_processes(args.version, args.workers or args.version)
    else:
        test_inference(args.version)
