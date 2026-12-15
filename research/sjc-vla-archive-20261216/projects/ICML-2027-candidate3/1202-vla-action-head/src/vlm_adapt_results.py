"""Read the native development receipts and compare the paired adapter arms."""

import argparse
import json
from pathlib import Path

import numpy as np

from pack_labels import atomic_json
from paired_results import contrast
from vlm_adapt_data import Panel


SEEDS = (1202, 1203, 1204)
VERSIONS = ('v1.1', 'v2.2')


def name(mode, seed):
    return f'vlm_adapt-{mode}-s{seed}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    development = Panel('TUNE-dev')
    sessions = {row['token']: row['session'] for row in development.rows}
    train = json.loads((args.train / 'PASS.json').read_text())
    score = json.loads((args.native / 'PASS.json').read_text())
    if train['seeds'] != list(SEEDS) or score['status'] != 'PASS':
        raise ValueError('Missing paired seed results')
    results = {}
    for version in VERSIONS:
        directory = args.native / version
        receipt = json.loads((directory / 'summary.json').read_text())
        if receipt['split'] != 'TUNE' or receipt['tokens'] != len(sessions):
            raise ValueError('Scoring population changed')
        modes = ('frozen', 'post', 'vlm')
        if set(receipt['policies']) != {name(mode, seed) for mode in modes for seed in SEEDS}:
            raise ValueError('Scores do not cover all matched arms and seeds')
        score_by_seed = {mode: [receipt['policies'][name(mode, seed)]['metrics']['score'] for seed in SEEDS]
                         for mode in modes}
        mean_score = {mode: float(np.mean(values)) for mode, values in score_by_seed.items()}
        comparisons = {}
        for arm, control in [('vlm', 'frozen'), ('vlm', 'post'), ('post', 'frozen')]:
            comparisons[f'{arm}_minus_{control}'] = contrast(
                directory, [name(arm, seed) for seed in SEEDS], [name(control, seed) for seed in SEEDS],
                sessions, np.random.default_rng(12022026), 4000,
            )
        results[version] = {'mean_score': mean_score, 'scores_by_seed': score_by_seed, 'comparisons': comparisons}
    output = {'status': 'PASS', 'units': 'fraction', 'seeds': list(SEEDS), 'dev_tokens': len(sessions),
              'source_recordings': len(set(sessions.values())), 'fit_count': train['train_count'],
              'epoch': train['selected_epoch'], 'seconds_native_scoring': score['seconds'], 'versions': results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, output)
    print(json.dumps({v: results[v]['mean_score'] for v in VERSIONS}, ensure_ascii=False))


if __name__ == '__main__':
    main()
