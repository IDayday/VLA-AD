"""Evaluate actual acquisition outcomes by independent recording."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import median


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results', type=Path, nargs='+', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
rows = [json.loads(p.read_text()) for folder in args.results for p in sorted(folder.glob('????????????????.json'))]
if not rows or len({r['scenario']['recording'] for r in rows}) != len(rows):
    parser.error('Expected a nonempty, unique-recording population')
errors = {r['scenario']['token']: r['error'] for r in rows if 'error' in r}
valid = [r for r in rows if 'error' not in r]
if not valid:
    parser.error(f'No successful receipts. Encountered {errors}')


def wall_comparison(method, baseline):
    pairs = [(r['methods'][method]['wall_s'], r['methods'][baseline]['wall_s']) for r in valid]
    r = random.Random(12012026)
    ratios = []
    for _ in range(10000):
        points = r.choices(pairs, k=len(pairs))
        ratios.append(sum(p[0] for p in points) / sum(p[1] for p in points))
    ratios.sort()
    return {'ratio_of_sum': sum(p[0] for p in pairs) / sum(p[1] for p in pairs),
            'bootstrap_95pct_recording': [ratios[249], ratios[9749]],
            'median_paired_ratio': median(p[0] / p[1] for p in pairs)}


summary = {'cases': len(rows), 'valid_cases': len(valid), 'errors': errors,
           'cities': dict(Counter(row['scenario']['city'] for row in valid)),
           'proposal_errors': {row['scenario']['token']: row['proposal_errors'] for row in valid if row['proposal_errors']},
           'oracle': {}, 'methods': {},
           'comparisons': {
               'across_vs_within': wall_comparison('across', 'within'),
               'across_vs_memo': wall_comparison('across', 'memo'),
               'within_vs_memo': wall_comparison('within', 'memo'),
               'memo_vs_stock': wall_comparison('memo', 'stock')},
           }
for key in ('total_cells', 'geometry_cells', 'uncertain_cells', 'unique_ordinary_exact_input_cells',
            'repeated_ordinary_input_cells', 'oracle_min_within_action_sources', 'oracle_min_across_action_sources',
            'oracle_extra_sources_possible_to_save'):
    summary['oracle'][key] = sum(r['oracle'][key] for r in valid)
for method in ('stock', 'memo', 'within', 'across'):
    counts, times, work = Counter(), Counter(), Counter()
    for row in valid:
        m = row['methods'][method]
        counts.update(m['counts'])
        times.update(m['parts_s'])
        work.update(m['work'])
    summary['methods'][method] = dict(counts=dict(counts), per_scene_wall_sum_s=sum(r['methods'][method]['wall_s'] for r in valid),
                                     parts_sum_s=dict(times), work=dict(work),
                                     hard_positive_without_native=sum(r['oracle']['positive_labels_without_rollout'].get(method, 0) for r in valid))
summary['methods']['across']['native_sources_saved_vs_within'] = (
    summary['methods']['within']['counts'].get('queried', 0) - summary['methods']['across']['counts'].get('queried', 0))
with args.output.open('x') as out:
    json.dump(summary, out, indent=2)
    out.write('\n')
