"""Validate the NavSafe episode panel and aggregate the upstream scores."""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from navsafe_eval import COMMIT, DATA, EDGE, EDGE_WEIGHTS, REPO, write_json

sys.path.insert(0, str(REPO))
from navsafe.benchmark.eval.scenario_taxonomy import LEAF_NAMES
from navsafe.tools.report import _aggregate, _load_cells, main as upstream_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    plan = json.loads((run / 'PLAN.json').read_text())
    expected = set(plan['scenes'])
    model = plan.get('model', 'pdm_closed')
    checkpoint = plan.get('checkpoint', 'none')
    if (model, checkpoint) not in {('pdm_closed', 'none'), (EDGE, str(EDGE_WEIGHTS))}:
        raise ValueError('Unexpected checkpoint or NavSafe policy')
    if plan['commit'] != COMMIT or len(plan['scenes']) != len(expected):
        raise ValueError('Unexpected source commit or duplicate scenes')
    if args.full:
        inventory = {path.name for path in (DATA / 'full_test').iterdir() if path.is_dir()}
        if expected != inventory or len(expected) != 280:
            raise ValueError('Final NavSafe acceptance requires all 280 benchmark scenes')
    receipts = {p.stem: json.loads(p.read_text()) for p in (run / 'receipts').glob('*.json')}
    cells = _load_cells(run)
    if set(receipts) != expected or set(cells) != expected:
        raise ValueError(f'Missing receipts {sorted(expected - set(receipts))} or metric cells '
                         f'{sorted(expected - set(cells))}')

    leaves, recipes = defaultdict(dict), defaultdict(dict)
    edge_queries = []
    for token in sorted(expected):
        receipt, cell = receipts[token], cells[token]
        if (receipt['token'], receipt['seed'], receipt['exit_code'], receipt['status']) != (
                token, plan['seed'], 0, cell['status']):
            raise ValueError(f'Scene receipt mismatch: {token}')
        if cell['status'] not in {'excluded', 'scored'}:
            raise ValueError(f'Unexpected NavSafe score status: {token} {cell["status"]}')
        if cell['status'] == 'scored' and (not isinstance(cell['success'], bool)
                                           or cell['driving_score'] is None):
            raise ValueError(f'Missing NavSafe result: {token}')
        manifest = json.loads((DATA / 'full_test' / token / 'manifest.json').read_text())
        leaf, = manifest['scenario_meta']['taxonomy_leaves']
        if cell['taxonomy'] != leaf or leaf not in LEAF_NAMES:
            raise ValueError(f'Taxonomy mismatch: {token} {cell["taxonomy"]}')
        leaves[leaf][token] = cell
        meta = json.loads((run / 'scenarios' / token / 'run_meta.json').read_text())
        effective = meta['args']
        mode = 'edited' if effective.get('recipe') else 'unedited'
        if (meta['git_sha'], effective['model_type'], effective['checkpoint'],
                effective['eval_seed'], effective['traffic_mode']) != (
                COMMIT, model, checkpoint, plan['seed'],
                'navsafe' if mode == 'edited' else 'semi_reactive'):
            raise ValueError(f'Unexpected evaluation config: {token}')
        if model == EDGE:
            if (effective['sim_dt'], effective['replan_rate'], effective['controller'],
                    effective['execution_mode'], effective['terminate_on_collision'],
                    effective['route_time_limit_s']) != (0.1, 5, 'lqr', 'controller', True, 120.0):
                raise ValueError(f'Unexpected Edge execution config: {token}')
            audit_path = run / 'scenarios' / token / 'edge-inference.jsonl'
            audit = [json.loads(row) for row in audit_path.read_text().splitlines()]
            if not audit:
                raise ValueError(f'Edge never took control: {token}')
            handoff = effective['ego_replay_frames']
            period = effective['replan_rate']
            for i, row in enumerate(audit):
                frame = handoff + i * period
                padded_cameras = (2 * sum(frame < age for age in (20, 10, 5, 1, 0))
                                  + 4 * sum(frame < age for age in (10, 1, 0)))
                if (row['frame'] != frame or row['seed'] != plan['seed'] + frame
                        or row['input_frames'] != 22 or row['image_shape'] != [22, 1, 3, 324, 576]
                        or row['camera_padded'] != padded_cameras
                        or row['ego_padded'] != max(0, 19 - frame)):
                    raise ValueError(f'Edge observation protocol mismatch: {token} frame {frame}')
            edge_queries.extend(audit)
        recipes[mode][token] = cell

    if args.full and (set(leaves) != set(LEAF_NAMES) or any(len(rows) != 10 for rows in leaves.values())):
        raise ValueError('Unexpected taxonomy coverage')
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], '--run', str(run)]
        if upstream_report():
            raise RuntimeError('Upstream NavSafe aggregation failed')
    finally:
        sys.argv = original_argv

    by_leaf = {leaf: _aggregate(rows) for leaf, rows in sorted(leaves.items())}
    categories = {}
    for prefix, name in {'C': 'TC', 'R': 'VRUC', 'V': 'TV', 'I': 'TI'}.items():
        rates = [entry['success_rate'] for leaf, entry in by_leaf.items()
                 if leaf.startswith(prefix + '-') and entry['success_rate'] is not None]
        if rates:
            categories[name] = {'ability': statistics.fmean(rates), 'covered_event_types': len(rates)}
    summary = {
        'status': 'SCORED', 'scope': 'full_test' if args.full else 'smoke',
        'planned': len(expected), 'seed': plan['seed'], 'commit': plan['commit'],
        'model': model, 'checkpoint': checkpoint,
        'renderer': plan['renderer'], 'overall': _aggregate(cells), 'categories': categories,
        'by_event_type': by_leaf,
        'by_recipe': {mode: _aggregate(rows) for mode, rows in sorted(recipes.items())},
    }
    if edge_queries:
        summary['edge_inference'] = {
            'queries': len(edge_queries),
            'with_camera_padding': sum(row['camera_padded'] > 0 for row in edge_queries),
            'with_ego_padding': sum(row['ego_padded'] > 0 for row in edge_queries),
            'median_seconds': statistics.median(row['seconds'] for row in edge_queries),
        }
    write_json(run / 'ACCEPTANCE.json', summary)


if __name__ == '__main__':
    main()
