"""Replay an unchanged HUGSIM-qualified action head on complete native NavHard."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from hug_search import ROOT, RUNTIME, TASK, digest, read, unchanged
from readout import RULES, apply


BASE = TASK / 'runtime/edge-local-consensus/control-audit/official/NAVHARD'
REFERENCE = 'same-epsilon-ungated'


def admit(name):
    path = ROOT / 'hug-full-audit' / (name + '.json')
    arm = 'target-' + name
    accepted = read(path)
    native_proof = RUNTIME / arm / 'full' / 'complete.json'
    directly_observed = read(native_proof)
    aggregate = accepted['motion_and_scores']['complete']
    hd = aggregate['strategies'][arm]['mean']['hdscore']
    if (digest(native_proof) != accepted['native_receipts'][arm] or aggregate['episodes'] != 436
            or aggregate['reconstructions'] != 81 or abs(hd - directly_observed['scores']['hdscore']) > 1.e-9
            or hd < .45):
        raise ValueError('This exact A/B identity has no accepted full HUGSIM result at or above 0.45')
    identity = accepted['eligibility'][arm]
    if not identity['NAVTEST'] or any(row['candidate_rule'] != RULES[name] for row in identity['NAVTEST'].values()):
        raise ValueError('The complete HUGSIM result is tied to a different NAVTEST rule')
    return {'proof': digest(path), 'HUGSIM_HD': hd, **identity}


def replay(name):
    replay_exact(name, admit(name), lambda _, p, q: apply(p, q, RULES[name]), ROOT / 'NAVHARD' / name)


def replay_exact(name, admission, predict, home):
    from official import BINDING, HARD_MAPPING, METRICS, load_cohort, load_mapping, official_rows
    from physical_eval import assets

    tokens, poses, _, ranking, _ = assets('NAVHARD')
    keys = list(tokens.astype(str))
    if len(set(keys)) != 5912 or poses.shape != (5912, 65, 8, 3) or ranking.shape != (5912, 64, 2):
        raise ValueError('Incomplete causal proposal or score cache')
    exact_reference = apply(poses, ranking, {'column': 'joint', 'epsilon': .008, 'alpha': 1 / 3})
    ref_path = BASE / (REFERENCE + '.json')
    ref = read(ref_path)
    if set(ref) != set(keys) or not np.array_equal(exact_reference, np.asarray([ref[k] for k in keys], dtype=np.float32)):
        raise ValueError('The shared physical readout changed the already accepted matched comparator')
    predictions = predict(keys, poses, ranking)
    if predictions.shape != (5912, 8, 3) or not np.isfinite(predictions).all():
        raise ValueError('Invalid deployment predictions')
    forecast = home / (name + '.json')
    unchanged(forecast, dict(zip(keys, predictions.tolist(), strict=True)))
    formal = home / 'native'
    proof = formal / 'complete.json'
    if not proof.is_file():
        with TemporaryDirectory(dir=home) as tmp:
            stage = Path(tmp) / 'formal'
            argv = [sys.executable, '-Bu', 'src/score_policies.py', '--split', 'NAVHARD', '--protocol', 'navhard',
                    '--workers', '16', '--predictions', f'{name}={forecast}', '--output', str(stage)]
            subprocess.run(argv, check=True, cwd=TASK, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1',
                           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
            stage.rename(formal)
    native = read(proof)
    ref_dir = BASE / 'native-navhard'
    ref_proof = ref_dir / 'complete.json'
    ref_native = read(ref_proof)
    for run, strategy, action in ((native, name, forecast), (ref_native, REFERENCE, ref_path)):
        if (run['protocol'] != 'navhard' or run['scenes'] != 5912 or run['groups'] != 225
                or not run['full_split_covered'] or run['hard_mapping_sha256'] != digest(HARD_MAPPING)
                or run['binding_sha256'] != digest(BINDING) or run['predictions'][strategy]['sha256'] != digest(action)):
            raise ValueError('Native NavHard did not replay the same complete 225 groups and 5,912 inputs')
    cohort = load_cohort(BINDING.read_bytes(), 'NAVHARD')
    mapping = load_mapping(HARD_MAPPING.read_bytes(), cohort, cohort)
    values = 100 * official_rows(formal, native, name, set(cohort), mapping)
    ref_values = 100 * official_rows(ref_dir, ref_native, REFERENCE, set(cohort), mapping)
    scene_logs = pd.read_csv(formal / name / 'per-scene.csv.gz', dtype={'token': str},
                             usecols=['log_name', 'token']).set_index('token')['log_name']
    source_recordings = [scene_logs.loc[a].rsplit('_', 2)[0] for a, _ in mapping]
    recordings, indexes, counts = np.unique(source_recordings, return_inverse=True, return_counts=True)
    if len(recordings) != 34:
        raise ValueError('Matched NavHard recordings changed')
    draws = np.random.default_rng(271106).multinomial(len(recordings), np.full(len(recordings), 1 / len(recordings)), size=10000)
    difference = values - ref_values
    sums = np.stack([np.bincount(indexes, weights=x) for x in difference.T], axis=1)
    limits = np.quantile((draws @ sums) / (draws @ counts)[:, None], [.025, .975], axis=0).T
    pair = {metric: {'difference': float(x), 'ci95': ci.tolist()}
            for metric, x, ci in zip(METRICS, difference.mean(0), limits, strict=True)}
    result = {'strategy': name, 'frozen_identity': admission, 'forecast_sha256': digest(forecast),
              'native_sha256': digest(proof), 'requests': 5912, 'groups': 225, 'recordings': len(recordings),
              'native_score': native['models'][name], 'reference': ref_native['models'][REFERENCE],
              'reference_native_sha256': digest(ref_proof), 'paired_difference': pair}
    unchanged(home / 'accepted.json', result)
    print(name, result['native_score']['value'], pair, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=RULES)
    replay(parser.parse_args().name)
