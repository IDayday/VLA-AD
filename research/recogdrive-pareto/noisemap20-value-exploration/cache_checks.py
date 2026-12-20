"""Audit the exact original G caches locally. No model, no scoring, no uploads."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'noisemap20-stage2/attribution'


def meta(path):
    return json.loads((ROOT / path).read_bytes())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def separate(a, scores):
    old, new = a['G0'], a['G1']
    mask = a['mask'].astype(bool)
    require(old.shape == new.shape == mask.shape, 'schedule')
    for idx in [old, new]:
        require(idx.dtype.kind in 'iu' and idx.min() >= 0 and idx.max() < len(scores), 'row id')
    changed = old != new
    require(not (changed & ~mask).any(), 'unexpected change')
    def passes(ix):
        return (scores[ix][..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
    require(passes(new[changed]).all(), 'G1 inserted a failure')
    repair = changed & ~passes(old)
    refresh = changed & ~repair
    return dict(repair=np.where(repair, new, old), refresh=np.where(refresh, new, old))


def split_table(root, high, out):
    m = meta('g19/table.json')
    with np.load(root / 'g19/targets.npz', allow_pickle=False) as d:
        a = {k: d[k] for k in m['fingerprints']}
    for k, x in a.items():
        require(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
                == m['fingerprints'][k], 'wrong schedule '+k)
    path = high.parent / 'v1.npy'
    require(digest(path) == m['sources']['score'], 'score table')
    schedules = separate(a, np.load(path, mmap_mode='r'))
    sizes = {k: int((v != a['G0']).sum()) for k, v in schedules.items()}
    require(sizes == dict(repair=9474, refresh=84417), 'replacement counts')
    with (out / 'split.private.npz').open('xb') as f:
        np.savez(f, rows=a['rows'], z=a['z'], **schedules)
    return sizes


def state(y, z, cutoff):
    # Order: fails F, passes but misses, W below threshold, W at/above.
    f = y[..., 7] == 1
    h = y[..., 8] == z
    return np.where(~f, 0, np.where(~h, 1, 2 + (y[..., 0] >= cutoff))).astype(int)


def paired(old, new, logs, seed=2071):
    require(old.shape == new.shape and len(old) == len(logs), 'pairing')
    _, g = np.unique(logs, return_inverse=True)
    pairs = 4*old.reshape(len(g), -1) + new.reshape(len(g), -1)
    hist = np.zeros((g.max()+1, 16), dtype=np.int64)
    np.add.at(hist, (g[:, None], pairs), 1)
    raw = hist.sum(0).reshape(4, 4)
    log_mean = hist / hist.sum(1, keepdims=True)
    def retain(x):
        den = x[..., 12:16].sum(-1)
        return np.divide(x[..., 15], den, out=np.full_like(den, np.nan), where=den > 0)
    w = np.random.default_rng(seed).multinomial(len(hist),
                                                  np.full(len(hist), 1/len(hist)), 10000)
    boot = retain(w @ log_mean)
    keep = np.isfinite(boot)
    r = retain(log_mean.mean(0))
    return dict(counts=raw.tolist(), log_equal_mass=log_mean.mean(0).reshape(4,4).tolist(),
                retained=int(raw[3,3]), lost=int(raw[3,:3].sum()), gained=int(raw[:3,3].sum()),
                retention_log_equal_ratio=float(r) if np.isfinite(r) else None,
                ci95=np.quantile(boot[keep], [.025, .975]).tolist() if keep.any() else None,
                undefined_resamples=int((~keep).sum()))


def panel(root, j):
    idx = meta('frozen/index.json')[j]
    p = root / f'frozen/panel-{j}.npz'
    require(digest(p) == idx['frozen'], 'unexpected panel')
    with np.load(p, allow_pickle=False) as a:
        logs, ids, z = a['logs'], a['ids'], a['route']
        ix = np.r_[0:16, 81:145]
        np.testing.assert_array_equal(a['control'][:, ix], np.tile(np.arange(8), (len(ids),10)))
        require(a['routes'].tolist() == idx['routes'], 'route order')
        require(a['keys'].tolist() == idx['keys'], 'keys')
    n, k = len(ids), len(idx['keys'])
    scores = {}
    for arm in ['G0','G1','G2']:
        path = root / f'g19/eval/60/{arm}/score-{j}.npz'
        ref = meta(f'controls/{n}/60/{arm}.json')['meta']
        require(digest(path) == ref['score_file'], 'score hash '+arm)
        with np.load(path, allow_pickle=False) as d:
            np.testing.assert_array_equal(d['ids'], ids)
            require(d['frozen'] == idx['frozen'] and d['weights'] == ref['weights'], 'checkpoint')
            y = d['y']
        require(y.shape == (n, 145+3*k, 9) and np.isfinite(y).all(), 'scores')
        scores[arm] = {'requested8': (y[:, :16].reshape(n, 2, 8, 9), np.arange(8))}
        scores[arm]['best_of_10_state'] = (y[:, ix].reshape(n, 10, 8, 9), np.arange(8))
        direct = y[:, 145:].reshape(n, 3, k, 9)
        for i, name in enumerate(idx['routes']):
            scores[arm][name] = (direct[:, i], z[:, i, None])
    result = {}
    for new, old in [('G2','G0'), ('G2','G1'), ('G1','G0')]:
        rows = result[new+'-'+old] = {}
        for name in scores[old]:
            for t in (80, 90):
                x, y = [state(*scores[a][name], t/100.) for a in (old, new)]
                if name == 'best_of_10_state':
                    x, y = x.max(axis=1), y.max(axis=1)
                r = paired(x, y, logs)
                if (n, new, old, name, t) == (992,'G2','G0','requested8',90):
                    c = np.array(r['counts'])
                    require(c[3].sum() == 3049 and c[:,3].sum() == 3105
                            and c[3,:2].sum() == 277, 'archived marginals')
                rows[f'{name}_{t}'] = r
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path, help='new private directory')
    parser.add_argument('--high', type=Path, help='original HIGH directory to split G1 schedule')
    args = parser.parse_args()
    result = {str(n): panel(args.archive, j) for j, n in enumerate((256, 992))}
    args.output.mkdir(parents=True, exist_ok=False)
    if args.high:
        result['changed_slots'] = split_table(args.archive, args.high, args.output)
    result['order'] = ['fail', 'pass_miss', 'W_low', 'W_high']
    (args.output/'retention.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
