"""Merge accepted two-arm AlpaSim cohorts into a four-arm comparison."""
import argparse
import asyncio
import csv
from pathlib import Path

import numpy as np

from alpa_runner import RUNTIME, SEED, bootstrap, gather, metrics, population, prior_stack, read, sha, write
from policy import ARMS


def summarize(root, baseline, batches):
    native, _ = prior_stack()
    native.ensure_cpu_libraries()
    from aggregate_campaign import aggregate

    established = read(baseline / 'complete.json')
    bound = baseline / 'first-and-native.json'
    initial = read(bound)
    if (established['status'] != 'ALPASIM_EVAL875_G2_OFFICIAL_COMPLETE' or established['seed'] != SEED
            or established['trace_and_receipt_sha256'] != sha(bound) or set(established['scores']) != set(ARMS[:2])):
        raise ValueError('Need accepted primary matched evaluation with the same cohort and seed')
    extra, cfg = asyncio.run(gather(batches, ARMS[2:], full=True))
    if set(extra) != set(initial) or set(extra) != set(population()):
        raise ValueError('Some supplemental policy scenes differ from the registered pair')
    for clip, group in extra.items():
        if group['first'] != initial[clip]['first']:
            raise ValueError(f'Supplementary actor started with a different frozen observation at {clip}')
    root.mkdir(parents=True, exist_ok=False)
    clips = sorted(initial)
    scores = {arm: metrics(baseline / arm / 'results-summary.json')[0] for arm in ARMS[:2]}
    result = dict(established['metrics'])
    expected_rules = metrics(baseline / ARMS[0] / 'results-summary.json')[1]
    for arm in ARMS[2:]:
        result[arm] = aggregate([extra[clip]['arms'][arm]['row'] for clip in clips], root / arm, cfg)
        scores[arm], rules = metrics(root / arm / 'results-summary.json')
        if set(scores[arm]) != set(clips) or rules != expected_rules:
            raise ValueError(f'Changed evaluator cohort or score criteria for {arm}')
        for clip in clips:
            proof = extra[clip]['arms'][arm]['row']
            if scores[arm][clip]['rollout_id'] != f"{SEED}__{proof['rollout_uuid']}":
                raise ValueError(f'Incorrect original scorer rollout for {clip}/{arm}')
    all_scores = np.array([[scores[arm][clip]['score'] for arm in ARMS] for clip in clips])
    diff = all_scores[:, :1] - all_scores[:, 1:]
    with (root / 'clips.csv').open('w') as sink:
        csv.writer(sink).writerows([['clip', *ARMS], *[[clip, *row] for clip, row in zip(clips, all_scores, strict=True)]])
    write(root / 'supplementary-first-and-native.json', extra)
    write(root / 'complete.json', {'status': 'ALPASIM_EVAL875_G2_COMPLETE_FOUR_ARM', 'scenes': len(clips), 'seed': SEED,
                                   'scores': dict(zip(ARMS, all_scores.mean(0).tolist(), strict=True)), 'metrics': result,
                                   'main_minus_comparators': {arm: {'mean': delta, 'paired_clip_ci95': ci}
                                     for arm, delta, ci in zip(ARMS[1:], diff.mean(0).tolist(), bootstrap(diff, 270986), strict=True)},
                                   'baseline_receipt_sha256': sha(baseline / 'complete.json'),
                                   'supplementary_trace_sha256': sha(root / 'supplementary-first-and-native.json'),
                                   'clips_sha256': sha(root / 'clips.csv')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('batches', type=Path, nargs='+')
    args = parser.parse_args()
    paths = [path.resolve() for path in (args.root, args.baseline, *args.batches)]
    if any(not path.is_relative_to(RUNTIME / 'alpasim') for path in paths):
        raise ValueError('All inputs and output must be inside the AlpaSim experiment directory')
    summarize(paths[0], paths[1], paths[2:])


if __name__ == '__main__':
    main()
