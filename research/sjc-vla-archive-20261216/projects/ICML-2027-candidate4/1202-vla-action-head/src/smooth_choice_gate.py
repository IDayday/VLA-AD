"""Check analytic examples, Torch parity, and smooth derivatives before the native panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_metric_data import MENU, PROTOCOLS, load_design
from features_data import TASK
from level_loss import level_objective
from smooth_choice_solve import (LOSSES, LOW, HIGH, MID, Preference,
                                 frozen_contract, select_hard_indices, solve_function, subset)


def examples():
    points = np.zeros((3, 32))
    points[:, 0] = [-1., 0., 1.]
    h = np.array([[0, 1], [0, 2], [1, 2]])
    witnesses = np.tile(points[1], (32, 1))
    recorded = {}
    for name, q in [('bad_midpoint', [1., 0., 1.]), ('good_midpoint', [0., 1., 0.]),
                    ('constant', [.5, .5, .5])]:
        for loss in LOSSES:
            values = np.array(q)
            row = solve_function(points, values, h, witnesses, loss)
            cells = row['high_cells']
            lower = min(x['lower'] for x in cells) - row['global']['upper']
            upper = min(x['upper'] for x in cells if x['upper'] is not None) - row['global']['lower']
            if name == 'bad_midpoint' and lower <= .001:
                raise ValueError(f'{loss} failed the strict analytic counterexample')
            if name != 'bad_midpoint' and upper > 1e-5:
                raise ValueError(f'{loss} failed the analytic high-compatible example')
            recorded[f'{name}-{loss}'] = [lower, upper]
    points[2] = points[1]
    for loss in LOSSES:
        row = solve_function(points, np.array([1., 0., 1.]), h, witnesses, loss)
        if not all(np.isfinite(c['lower']) for c in row['high_cells']):
            raise ValueError('Duplicate sites broke the decision bound')
    return recorded


def comparisons():
    jobs, _ = load_design()
    pairs = subset(jobs, 4)
    with np.load(MENU/'BANK.npz', allow_pickle=False) as bank:
        poses = bank['poses']
    rows = []
    rng = np.random.default_rng(270981)
    for job in jobs:
        if job['pair_id'] not in pairs:
            continue
        actions = np.array(poses[job['ids']], copy=True)
        for protocol in PROTOCOLS:
            q = job['scores'][protocol].astype(float)
            hard = select_hard_indices(actions, q)
            for loss in LOSSES:
                model = Preference(job['points'], q, hard, loss)
                d = rng.normal(size=32)
                d /= np.linalg.norm(d)
                z = .4 * MID + .6 * job['points'][2]
                if not ((z >= LOW) & (z <= HIGH)).all():
                    raise ValueError('Directional derivative reference is out of bounds')
                _, grad = model.evaluate(z)
                epsilon = 1e-5
                numerical = (model.evaluate(z + epsilon*d)[0] - model.evaluate(z-epsilon*d)[0]) / (2*epsilon)
                row = {'row': job['row'], 'protocol': protocol, 'loss': loss,
                       'derivative_abs': abs(numerical - grad @ d), 'numpy_double_torch_single_max_abs': None}
                if row['derivative_abs'] > 2e-7:
                    raise ValueError(f'Preference gradient disagrees on {row}')
                if loss != 'all_edge_softplus':
                    mode = 'hard_hinge' if loss == 'hard16_softplus' else 'hard_regression'
                    with torch.inference_mode():
                        t = torch.as_tensor(actions[None], dtype=torch.float32)
                        u = torch.as_tensor(q[None], dtype=torch.float32)
                        fn = lambda x: level_objective(x[None], t, u, mode, margin=.25)[0]
                        native = torch.vmap(fn)(t[0]).numpy().astype(float)
                    stable = [model.evaluate(z)[0] for z in job['points']]
                    row['numpy_double_torch_single_max_abs'] = float(np.max(np.abs(native-stable)))
                    if not np.allclose(native, stable, atol=8e-5, rtol=4e-5):
                        raise ValueError(f'Stable extension disagrees with the registered Torch objective: {row}')
                rows.append(row)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = {'contract_sha256': frozen_contract(), 'synthetic': examples(), 'actual_TRAIN': comparisons()}
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    print(len(result['synthetic']), len(result['actual_TRAIN']),
          max(r['numpy_double_torch_single_max_abs'] or 0. for r in result['actual_TRAIN']))
