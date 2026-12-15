"""Read the official nCoC per-scene DS and rank the 28 primary event codes."""

import ast
from collections import defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
MODEL_TASK = TASK.parent.parent / 'Alpamayo/1210-edge-navsim-llm-only'
NAVSAFE = Path('/mnt/data/NavSafe/full_test')
CASE_SUMMARY = MODEL_TASK / 'stage4/records/navsafe-plain-20261121.json'


def main():
    campaign = json.loads(CASE_SUMMARY.read_text(), parse_float=Decimal)
    if (campaign['status'], campaign['variant'], campaign['epoch'], campaign['seed'],
            campaign['coverage'], campaign['scored']) != ('PASS', 'plain', 4, 20261121, 280, 280):
        raise ValueError('Unexpected NAVSAFE evaluation protocol')
    taxonomy = MODEL_TASK / 'stage4/work/navsafe-source/navsafe/benchmark/eval/scenario_taxonomy.py'
    names = next(ast.literal_eval(node.value) for node in ast.parse(taxonomy.read_text()).body
                 if isinstance(node, ast.AnnAssign) and node.target.id == 'LEAF_NAMES')
    run = Path(campaign['output'])
    grouped = defaultdict(list)
    for path in sorted(NAVSAFE.glob('*/manifest.json')):
        manifest = json.loads(path.read_text())
        case = manifest['scenario_meta']
        (category,) = case['taxonomy_leaves']
        (source_label,) = case['taxonomy_leaf_names']
        token = manifest['token']
        accepted = json.loads((run / token / 'accepted.json').read_text(), parse_float=Decimal)
        if (accepted['status'], accepted['variant'], accepted['seed'], accepted['token']) != (
                'scored', 'plain', campaign['seed'], token):
            raise ValueError(f'Unknown scored evaluation record: {token}')
        if token != path.parent.name or not 0 <= accepted['driving_score'] <= 100:
            raise ValueError(f'Invalid NAVSAFE score or token: {token}')
        grouped[category].append(dict(token=token, log=manifest['log'],
            t_start_us=manifest['t_start_us'], t_stop_us=manifest['t_stop_us'],
            source_label=source_label, inserted_actors=case['has_inserted_actors'],
            driving_score=accepted['driving_score']))
    if set(grouped) != set(names) or any(len(v) != 10 for v in grouped.values()):
        raise ValueError('Expected ten test scenes for each of the 28 primary codes')
    tokens = {row['token'] for rows in grouped.values() for row in rows}
    if tokens != {path.parent.name for path in run.glob('*/accepted.json')}:
        raise ValueError('The accepted results and NAVSAFE manifests do not match')
    grand_mean = sum(row['driving_score'] for rows in grouped.values() for row in rows) / len(tokens)
    if abs(grand_mean - campaign['mean_driving_score']) > Decimal('1e-10'):
        raise ValueError('Recomputed DS does not match the formal score')

    ranking = sorted((sum(row['driving_score'] for row in rows) / len(rows), category)
                     for category, rows in grouped.items())
    output = [dict(rank=rank, category=category, label=names[category], scenes=10,
                   mean_ds=float(score), planned_samples=300 if rank <= 20 else 0,
                   reference_scenes=[dict(row, driving_score=float(row['driving_score']))
                                     for row in grouped[category]])
              for rank, (score, category) in enumerate(ranking, 1)]
    data = dict(status='PASS', checkpoint=campaign['checkpoint'], seed=campaign['seed'],
                official_receipt=str(CASE_SUMMARY), mean_ds=float(grand_mean), ranking=output)
    root = TASK / 'inputs'
    (root / 'navsafe-ranking.json').write_text(json.dumps(data, indent=2) + '\n')
    with (root / 'navsafe-ranking.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=[k for k in output[0] if k != 'reference_scenes'],
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(output)
    print(f'PASS {len(tokens)} scored scenes, {len(output)} event codes, mean DS {grand_mean:.4f}')
    for row in output:
        print(f'{row["rank"]:2}  {row["category"]:<4}  {row["mean_ds"]:8.4f}  {row["label"]}')


if __name__ == '__main__':
    main()
