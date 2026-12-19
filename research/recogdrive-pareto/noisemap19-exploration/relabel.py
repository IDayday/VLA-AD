"""Re-score archived S1 checked/*.npz on the server without a new rollout.
The public repo contains only aggregates. This script emits aggregates only.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from audit import one
from grouping import limits

STREAMS = dict(train=0, new=64, deploy=128)


def event_masks(z):
    y, goals = z['y'], z['goal']
    if goals.shape != (len(y), 2) or not np.isfinite(goals).all():
        raise ValueError('invalid targets')
    lo, hi = goals[:, :1], goals[:, 1:]
    if not (hi-lo >= 3-1e-7).all():
        raise ValueError('witnesses must have a gap of at least 3 m')
    passed = (z['official'][..., [1, 2, 4, 5, 6]] >= .999999).all(-1)
    same = passed & z['same'].astype(bool)
    path = passed & z['path'].astype(bool)
    if (same & ~path).any():
        raise ValueError('same must imply path')
    speed = np.maximum(2., 4*z['speed'].reshape(-1, 1))
    mid = (lo+hi)/2

    # Only compare successive rows for diagnostic factors. Numeric centers in
    # different coordinates are not physically identical targets.
    specs = [
        ('speed', z['old'], passed, speed-1, speed+1, .8),
        ('tracked_speed', y, passed, speed-1, speed+1, .8),
        ('tracked_speed_path', y, path, speed-1, speed+1, .8),
        ('tracked_speed_same', y, same, speed-1, speed+1, .8),
        ('center_only', y, same, mid-1, mid+1, .8),
        ('span_only', y, same, lo, hi, .8),
        ('witness', y, same, lo, hi, .4),
        ('witness_02', y, same, lo, hi, .2),
        ('witness_06', y, same, lo, hi, .6),
        ('witness_path', y, path, lo, hi, .4),
        ('witness_F', y, passed, lo, hi, .4),
        ('center_narrow', y, same, mid-1, mid+1, .4),
    ]
    for name, value, gate, left, right, eps in specs:
        yield name, gate & (abs(value-left) <= eps), gate & (abs(value-right) <= eps), gate
    # Outer thirds of the interval, no extrapolation. A geometric sensitivity
    # analysis only; it does not certify every interior point as executable.
    u = (y-lo)/(hi-lo)
    yield 'outer_thirds', same & (u >= 0) & (u <= 1/3), same & (u >= 2/3) & (u <= 1), same


def measure(z, model, check=True):
    for name, a, b, gate in event_masks(z):
        if (a & b).any():
            raise ValueError('target bins overlap')
        for stream, offset in STREAMS.items():
            sl = slice(offset, offset+64)
            x, y = a[:, sl], b[:, sl]
            xhit, yhit = x.any(1), y.any(1)
            both = xhit & yhit
            in_group = x.reshape(-1, 16).any(1) & y.reshape(-1, 16).any(1)
            positions = np.where(x, "S", np.where(y, "L", "OTHER"))
            bounds = np.array([limits(row, 16) for row in positions])
            fields = dict(S=int(x.sum()), L=int(y.sum()), S_frames=int(xhit.sum()),
                          L_frames=int(yhit.sum()), both=int(both.sum()),
                          valid_same=int(gate[:, sl].sum()))
            if check and name in ('speed', 'witness'):
                keys = dict(model=model, kind=name, fold='all', stream=stream)
                base = one('events', **keys)
                for key, value in fields.items():
                    if value != int(base[key]):
                        raise ValueError((keys, key, value, base[key]))
                if stream != 'deploy' and in_group.sum() != int(one('group_opportunity', **keys)['dual']):
                    raise ValueError(('dual', keys))
            yield dict(model=model, event=name, stream=stream, frames=len(a), **fields,
                       any_frames=int((xhit | yhit).sum()), dual16=int(in_group.sum()),
                       blocks16=len(in_group), min_dual16=int(bounds[:, 0].sum()),
                       max_dual16=int(bounds[:, 1].sum()), gate_without_either=int(gate[:, sl].sum()-x.sum()-y.sum()))


def spread(z, model):
    """Count same-path progress spread among valid samples, no mode claim."""
    passed = (z['official'][..., [1, 2, 4, 5, 6]] >= .999999).all(-1)
    valid = passed & z['same'].astype(bool) & np.isfinite(z['y'])
    for stream, offset in STREAMS.items():
        sl = slice(offset, offset+64)
        for size in (16, 64):
            y = z['y'][:, sl].reshape(-1, size)
            v = valid[:, sl].reshape(-1, size)
            ranges = np.where(v, y, -np.inf).max(1)-np.where(v, y, np.inf).min(1)
            for d in (1., 2., 3., 5.):
                yield dict(model=model, stream=stream, slots=size, threshold_m=d,
                           groups=len(v), two_valid=int((v.sum(1) >= 2).sum()),
                           reached_span=int((ranges >= d).sum()))


def load(folder, model):
    keys = ['official', 'path', 'same', 'y', 'old', 'speed', 'goal']
    chunks = []
    for i in range(128):
        with np.load(folder / f'{model}{i:03}.npz', allow_pickle=False) as entry:
            chunks.append({k: entry[k] for k in keys})
    z = {k: np.stack([e[k] for e in chunks]) for k in keys}
    if z['y'].shape != (128, 192) or z['official'].shape != (128, 192, 7):
        raise ValueError('unexpected S1 cache layout')
    return z


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('checked', type=Path)
    cli.add_argument('--spread', action='store_true')
    args = cli.parse_args()
    rows = []
    for model in ('IL', 'C2'):
        z = load(args.checked, model)
        base = list(measure(z, model))
        rows.extend(spread(z, model) if args.spread else base)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
