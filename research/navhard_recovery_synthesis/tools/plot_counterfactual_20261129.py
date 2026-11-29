"""Visualize a single matched-ego physical counterfactual; not an acceptance test."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    labels = {'native': 'Native traffic', 'lead_fast': 'Faster lead', 'lead_slow': 'Slower lead'}
    colors = {'native': '#396ab1', 'lead_fast': '#28a37a', 'lead_slow': '#d06a43'}
    fig, (ax, av) = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    reference_ego = None
    for row in manifest['variants']:
        name = row['name']
        report = json.loads(Path(row['worlds']).read_text())
        step = report['takeover_step']
        frame = report['branches']['route_follow']['world'][step]
        ego = np.asarray(frame['ego_rear_axle_state'])
        if reference_ego is None:
            reference_ego = ego
        assert np.array_equal(reference_ego, ego)
        target_path = Path(row['teacher_summary']).parent / 'teacher.npz'
        with np.load(target_path, allow_pickle=False) as d:
            target = d['teacher_physical_frame']
        assert target.shape == (8, 3)
        ax.plot(np.r_[0, target[:, 0]], np.r_[0, target[:, 1]], '-o', ms=3,
                color=colors[name], label=labels[name])
        lead = next(x for x in frame['actors'] if x['track_token'] == '0ff1b06cf6175b56')
        delta = np.asarray(lead['center_xy_heading'][:2]) - ego[:2]
        c, s = math.cos(ego[2]), math.sin(ego[2])
        xy = np.array([c*delta[0]+s*delta[1], -s*delta[0]+c*delta[1]])
        ax.scatter(*xy, color=colors[name], marker='s', s=45, zorder=5)
        av.bar(labels[name], math.hypot(*lead['velocity_xy']), color=colors[name])
    ax.set(xlabel='Forward from ego rear axle (m)', ylabel='Left from ego rear axle (m)',
           title='Executed 4 s teacher targets; squares = lead at decision')
    ax.grid(alpha=.25); ax.legend(); ax.set_aspect('equal', adjustable='datalim')
    av.set(ylabel='Lead speed at decision (m/s)', title='Same ego state, different lead history')
    av.set_ylim(bottom=0); av.grid(axis='y', alpha=.25)
    fig.suptitle('One TRAIN scene: physics-only diagnostic, not qualified training data', fontsize=12)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=140)
    print(a.output.resolve())


if __name__ == '__main__':
    main()
