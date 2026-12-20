"""Paired offline supervision and one-call routing. All scores here are in [0,1]."""
import argparse
from pathlib import Path
import numpy as np

NAMES = ('dS','dF','dW','dWS','dW90','lose_F','lose_DAC','lose_W90','fail_cost')


def targets(y, base):
    """y: [scene, common noise key, request, 9]. base is chosen before generation."""
    y, base = np.asarray(y), np.asarray(base)
    if y.ndim != 4 or y.shape[2:] != (8,9) or not y.shape[1] or not np.isfinite(y).all():
        raise ValueError('expected finite [n,k,8,9]')
    if base.shape != (len(y),) or base.dtype.kind not in 'iu' or not ((base>=0)&(base<8)).all():
        raise ValueError('reference ids')
    s = y[..., 0].astype(np.float64)
    f = (y[..., [1,2,4,5,6]] >= .999999).all(-1)
    np.testing.assert_array_equal(f, y[..., 7])
    np.testing.assert_allclose(s, y[...,1]*y[...,2]*(5*y[...,3]+5*y[...,4]+2*y[...,5])/12,
                               atol=1e-6, rtol=0)
    dac = y[..., 2] >= .999999
    w = f & (y[..., 8] == np.arange(8))
    high = w & (s >= .90)
    def ref(x):
        return x[np.arange(len(y)), :, base][:,:,None]
    def delta(x):
        return x.astype(float)-ref(x)
    loss = ref(f) & ~f
    t = np.stack([delta(s), delta(f), delta(w), delta(w*s), delta(high), loss,
                  ref(dac) & ~dac, ref(high) & ~high, loss*np.maximum(ref(s)-s,0)], -1)
    return t.mean(axis=1)


def route(pred, base, *, min_gain, max_fail, max_dac, max_old_high_loss, penalty):
    """Use only predicted conditional means in NAMES order. Hold on ties with base."""
    x, base = np.asarray(pred), np.asarray(base)
    cfg = np.asarray([min_gain,max_fail,max_dac,max_old_high_loss,penalty])
    if (x.shape != (len(base),8,len(NAMES)) or not np.isfinite(x).all()
            or base.shape != (len(x),) or base.dtype.kind not in 'iu'
            or not ((base>=0)&(base<8)).all() or not np.isfinite(cfg).all() or (cfg<0).any()):
        raise ValueError('predictions, ids or cutoffs')
    ds, df, dw, dws, _, loss, dac, old, cost = np.moveaxis(x, -1, 0)
    eligible = ((df >= 0) & (dw >= 0) & (dws >= 0)
                & (loss <= max_fail) & (dac <= max_dac) & (old <= max_old_high_loss))
    eligible[np.arange(len(x)),base] = False
    value = np.where(eligible, ds-penalty*cost.clip(0,1), -np.inf)
    return np.where(value.max(1) > min_gain, value.argmax(1), base)


def native(folder, sha):
    files = sorted(folder.glob('train-*.npz'))
    if not files:
        raise ValueError('missing original train shards')
    rows, choices = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as d:
            if d['sha'].item() != sha or d['keys'].tolist() != [631107,631117,631127]:
                raise ValueError('original model and key order required')
            pi = d['pi']
            if pi.shape != (len(d['row']),8) or not np.isfinite(pi).all() or (pi < 0).any():
                raise ValueError('invalid prior')
            np.testing.assert_allclose(pi.sum(-1), 1., atol=1e-5, rtol=0)
            rows.append(d['row'])
            choices.append(pi.argmax(-1))
    return np.concatenate(rows), np.concatenate(choices)


def save(labels, reference, dest):
    """Reference: stage2 directory or npz with row, base, sha. Join by row, never by position."""
    with np.load(labels, allow_pickle=False) as a:
        rows = a['row']
        if Path(reference).is_dir():
            ids, refs = native(Path(reference), a['sha'].item())
        else:
            with np.load(reference, allow_pickle=False) as b:
                if a['sha'].item() != b['sha'].item():
                    raise ValueError('model mismatch')
                ids, refs = b['row'], b['base']
        if (rows.ndim != 1 or ids.shape != rows.shape or len(np.unique(rows)) != len(rows)
                or not np.array_equal(np.sort(rows),np.sort(ids))
                or a['score'].shape!=(len(rows),25,9) or refs.shape != rows.shape):
            raise ValueError('row, model or table mismatch')
        base = refs[ids.argsort()[np.searchsorted(np.sort(ids), rows)]]
        values = targets(a['score'][:,:24].reshape(len(rows),3,8,9), base)
        with Path(dest).open('xb') as f:
            np.savez(f, row=rows, sha=a['sha'], base=base, targets=values, names=NAMES)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('labels')
    p.add_argument('reference')
    p.add_argument('dest')
    args = p.parse_args()
    save(args.labels, args.reference, args.dest)
