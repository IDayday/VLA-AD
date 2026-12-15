"""Extract fixed-seed NAVTEST geometry and clock effects from the official per-anchor tables."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from contrast import contrasts, estimate, input_frames
from recordings import session


ROOT = Path(__file__).resolve().parents[2]


def main():
    results = ROOT / 'results/v2'
    rows = []
    receipts = {}
    for seed in range(20261121, 20261124):
        folder = results / f'dlc-qwen-test-{seed}'
        source = folder / 'acceptance.json'
        data = source.read_bytes()
        receipt = json.loads(data)
        cells, identity = input_frames([folder])
        if identity != ('TEST', seed, 12146) or receipt['paired_ec'] != 10040:
            raise ValueError(f'Unexpected canonical NAVTEST receipt for {seed}')
        receipts[str(seed)] = hashlib.sha256(data).hexdigest()
        groups = np.array([session(name) for name in cells['aa'].log_name])
        for metric in ('score', 'two_frame_extended_comfort'):
            values = {name: frame[metric].to_numpy(dtype=float) * 100 for name, frame in cells.items()}
            for name, scores in values.items():
                arm = receipt['cells'][name]
                expected = arm['value'] if metric == 'score' else arm['metric_values'][metric]
                if not np.isclose(np.nanmean(scores), expected, rtol=0, atol=1e-9):
                    raise ValueError(f'Official table mismatch for {seed} {name} {metric}')
            effects = contrasts(values)
            named = ('native_delta', '4s_geometry', '4s_clock', '4s_interaction',
                     '5s_geometry', '5s_clock', '5s_interaction')
            points, lows, highs, counts, sessions = estimate(np.column_stack([effects[n] for n in named]), groups)
            for index, name in enumerate(named):
                rows.append(dict(seed=seed, metric=metric, effect=name, mean=points[index], low=lows[index],
                                 high=highs[index], anchors=counts[index], sessions=sessions[index]))
    out = results / 'seed-canonical'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'effects.csv', index=False)
    audit = dict(status='accepted', input_receipts=receipts, seeds=len(receipts), contrasts=len(rows),
                 bootstrap='5000 draws of all complete recording sessions with replacement; equal-weight anchors')
    (out / 'acceptance.json').write_text(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    main()
