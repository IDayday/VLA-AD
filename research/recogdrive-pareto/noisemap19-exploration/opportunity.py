"""Diagnostic only. Sampled-pool regret, no gradient and no model update.

Compare a 16-sample prefix to all 64 in the SAME S1 stream. Quantify whether
the best score was missed because a progress bin was absent or because samples
in already represented bins were worse. Bins are NOT semantic behaviors.
"""
import argparse
import csv
import sys

import numpy as np

from relabel import load, measure, STREAMS


def empirical_gap(labels, utility, use):
    """One scene, admissible candidates only. Reference includes candidates in use."""
    b, u, keep = np.asarray(labels), np.asarray(utility, float), np.asarray(use)
    if (b.ndim != 1 or b.shape != u.shape or b.shape != keep.shape or keep.dtype != bool
            or not np.isfinite(u).all() or not keep.any()):
        raise ValueError("finite scores, same shape, nonempty admissible prefix required")
    represented = np.isin(b, b[keep])
    oracle, restricted, actual = u.max(), u[represented].max(), u[keep].max()
    return float(oracle-restricted), float(restricted-actual)


def analyze(z, model):
    valid = (z['official'][..., [1, 2, 4, 5, 6]] >= .999999).all(-1)
    valid &= z['same'].astype(bool) & np.isfinite(z['y'])
    lo, hi = z['goal'][:, :1], z['goal'][:, 1:]
    if not np.all(hi > lo):
        raise ValueError('nonpositive width')
    pos = (z['y']-lo)/(hi-lo)
    for stream, j in STREAMS.items():
        sl = slice(j, j+64)
        for nbin in (1, 2, 3, 5):
            # Clip normalized progress to the outer bins; retain all admissible samples.
            labels = np.digitize(pos, np.arange(1, nbin)/nbin)
            for metric, values in [('PDMS', z['official'][..., 0]),
                                   ('toward_L', np.exp(-abs(z['y']-hi)/3)),
                                   ('toward_S', np.exp(-abs(z['y']-lo)/3))]:
                counts = dict(no_valid_pool=0, no_valid_prefix=0, comparable=0)
                gaps = []
                for i, ok in enumerate(valid[:, sl]):
                    prefix = np.arange(64)[ok] < 16
                    if not ok.any():
                        counts['no_valid_pool'] += 1
                    elif not prefix.any():
                        counts['no_valid_prefix'] += 1
                    else:
                        counts['comparable'] += 1
                        gaps.append(empirical_gap(labels[i, sl][ok], values[i, sl][ok], prefix))
                avg = np.mean(gaps, axis=0) if gaps else (None, None)
                yield dict(model=model, stream=stream, bins=nbin, metric=metric,
                           total=len(valid), **counts, missing_bin=avg[0], within_bin=avg[1],
                           total_gap=sum(avg) if gaps else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checked')
    args = parser.parse_args()
    from pathlib import Path
    rows = []
    for model in ('C2', 'IL'):
        z = load(Path(args.checked), model)
        list(measure(z, model))  # check both archived definitions before reporting
        rows.extend(analyze(z, model))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
