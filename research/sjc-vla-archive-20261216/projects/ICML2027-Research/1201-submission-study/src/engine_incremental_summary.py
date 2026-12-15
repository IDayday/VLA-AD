"""Summarize the 12-recording incremental campaign with all strata denominators."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median


cli = ArgumentParser(description=__doc__)
cli.add_argument('--results', type=Path, nargs='+', required=True)
cli.add_argument('--manifest', type=Path, required=True)
cli.add_argument('--output', type=Path, required=True)
args = cli.parse_args()
manifest = json.loads(args.manifest.read_bytes())
indices = {x['token']: x for x in manifest['scenarios']}
receipts = {p.stem: p for folder in args.results for p in folder.glob('????????????????.json')}
if set(receipts) - set(indices):
    cli.error('Found a receipt outside the manifest')
methods = ('stock', 'prefix_incremental', 'across', 'prefix_within', 'prefix_hybrid')
per_scene, errors = [], {}
for token, record in indices.items():
    if token not in receipts:
        errors[token] = 'missing receipt'
        continue
    p = receipts[token]
    blob = json.loads(p.read_bytes())
    if 'error' in blob:
        errors[token] = blob['error']
        continue
    if not blob['exact_full_pose_and_velocity_parity'] or blob['scenario']['recording'] != record['recording']:
        raise ValueError(f'Unaccepted or misbound receipt {p}')
    change_counts = {}
    with gzip.open(p.parent / blob['per_step_counters'], 'rt') as src:
        for method, cases in json.load(src).items():
            stats = Counter()
            for case in cases:
                key = 'first_source' if case['compared_previous_source'] is None else 'compared_source'
                stats[f'{key}_worlds'] += 1
                for step in case['steps']:
                    stats[f'{key}_changed_actor_steps'] += len(step['changed_numerical_read_ids'])
                    stats[f'{key}_native_solver_calls'] += len(step['native_euler_ids'])
                    stats[f'{key}_native_box_rebuilds'] += len(step['projected_box_rebuild_ids'])
            change_counts[method] = dict(stats)
    compact = {m: {k: blob['methods'][m][k] for k in ('wall_s', 'counts', 'work', 'parts_s')} for m in methods}
    per_scene.append(dict(token=token, recording=record['recording'], stratum=record['density_stratum'],
                          actors_t0=record['t0_native_idm_radius_100m_count'], methods=compact,
                          native_target_cells=len(blob['methods']['stock']['records']),
                          proposal_errors=blob['proposal_errors'], per_step_change_counts=change_counts))


def summarize(records, expected):
    sums, counts = Counter(), {}
    for method in methods:
        flags, work = Counter(), Counter()
        for scenario in records:
            current = scenario['methods'][method]
            sums[method] += current['wall_s']
            flags.update(current['counts'])
            work.update(current['work'])
        counts[method] = dict(counts=dict(flags), native_work=dict(work), sum_per_scene_wall_s=sums[method])
    pairs = [('prefix_hybrid', 'prefix_incremental'), ('across', 'prefix_incremental'), ('prefix_hybrid', 'prefix_within')]
    comparisons = {f'{m}_versus_{b}': dict(sum_ratio=sums[m] / sums[b],
        median_paired_ratio=median(r['methods'][m]['wall_s'] / r['methods'][b]['wall_s'] for r in records))
        for m, b in pairs} if records else {}
    closed = [r for r in records if r['methods']['prefix_hybrid']['wall_s'] < r['methods']['prefix_incremental']['wall_s']]
    return dict(recordings_expected=expected, recordings_accepted=len(records),
                native_target_cells=sum(r['native_target_cells'] for r in records), methods=counts,
                wall_comparisons=comparisons, records_hybrid_faster_than_incremental=len(closed),
                cross_action_queries_avoided=counts['prefix_within']['counts'].get('queried', 0)
                                            - counts['prefix_hybrid']['counts'].get('queried', 0))


result = dict(full=summarize(per_scene, len(indices)), errors=errors, per_scene=per_scene,
              strata={k: summarize([x for x in per_scene if x['stratum'] == k], n)
                      for k, n in manifest['strata'].items()})
with args.output.open('x') as out:
    json.dump(result, out, indent=2)
    out.write('\n')
