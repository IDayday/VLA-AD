"""Check the real privileged box at t=0, independently of every native bit."""

import json

import numpy as np

from geometry_plan import OUT, RESULTS, axes, sha


def run(menu):
    plan_file = OUT / (menu + '-geometry-plan.json')
    plan = json.loads(plan_file.read_text())
    folder = RESULTS / ('world-bit-confirm' if menu == 'confirm8' else 'world-bit-transport')
    truth_geometry = RESULTS / 'motion-label-transport/blind54/true-geometry-audit.json'
    geometry = {i['id']: i for i in json.loads(truth_geometry.read_text())['rows']}
    records = []
    for row in plan['rows']:
        g = geometry[row['id']]
        with np.load(folder / 'inputs' / (row['id'] + '.npz')) as case:
            names = case['names'].tolist()
            starts = case['local_xy_yaw'][[names.index(a) for a in row['actions']], 0, :]
        actor_axes = axes(np.array(g['yaw_deviation_rad']))
        def initial_margin(pose):
            ego_axes = axes(pose[2])
            normals = np.concatenate((ego_axes, actor_axes))
            delta = np.array([g['gap_m'], g['lateral_deviation_m']]) - pose[:2]
            radii = (np.abs(normals @ ego_axes.T) @ np.array([1.5, .8])
                     + np.abs(normals @ actor_axes.T) @ (np.array([g['length_m'], g['width_m']]) / 2))
            return float((np.abs(normals @ delta) - radii).max())
        margins = np.array([initial_margin(pose) for pose in starts])
        records.append(dict(id=row['id'], unique_controls=len(starts),
                            min_separation_axis_margin_t0_m=float(margins.min()),
                            initial_overlaps=int((margins <= 0).sum())))
    return dict(plan_sha256=sha(plan_file), unique_controls=sum(r['unique_controls'] for r in records),
                min_separation_axis_margin_t0_m=min(r['min_separation_axis_margin_t0_m'] for r in records),
                initial_overlaps=sum(r['initial_overlaps'] for r in records), rows=records)


if __name__ == '__main__':
    results = {m: run(m) for m in ('qwen5', 'mixed26', 'confirm8')}
    with (OUT / 'true-geometry-initial-clock.json').open('w') as out:
        json.dump(results, out, indent=2)
    print({k: (v['unique_controls'], v['initial_overlaps'], v['min_separation_axis_margin_t0_m'])
           for k, v in results.items()})
