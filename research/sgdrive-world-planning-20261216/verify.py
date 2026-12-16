"""Offline replay of archived aggregates. Python 3.10 + NumPy. Never imports model code."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


def table(name, cases, groups):
    data = {}
    with gzip.open(OUT / (name + '.csv.gz'), 'rt', newline='') as stream:
        for row in csv.DictReader(stream):
            data.setdefault(row['arm'], []).append(row)
    index = None
    for rows in data.values():
        assert len(rows) == cases
        assert [int(row['case']) for row in rows] == list(range(cases))
        values = np.array([int(row['group']) for row in rows])
        assert np.array_equal(np.unique(values), np.arange(groups))
        if index is not None:
            assert np.array_equal(index, values)
        index = values
    return data, index


def column(rows, key):
    values = np.array([float({'True': 1, 'False': 0}.get(r[key], r[key])) for r in rows])
    assert np.isfinite(values).all()
    return values


def paired(index):
    counts = np.bincount(index)
    draws = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    denominator = counts[draws].sum(1)

    def ci(d):
        totals = np.bincount(index, weights=d)
        replicate = totals[draws].sum(1) / denominator
        return [d.mean(), *np.percentile(replicate, [2.5, 97.5])]

    return ci


def compute():
    result = {}
    data, group = table('navtest', 12146, 136)
    assert len(data) == 18
    samples = {k: column(v, 'score') * 100 for k, v in data.items()}
    for k, values in samples.items():
        assert values.min() >= 0 and values.max() <= 100
        assert sum(bool(x['two_frame_extended_comfort']) for x in data[k]) == 10040
    result['navtest'] = {k: v.mean() for k, v in samples.items()}
    ci = paired(group)
    checks = 0
    for version in [35, 36, 37, 38]:
        report = json.loads((OUT / f'v{version}_paired.json').read_text())
        for name, values in report['arms'].items():
            np.testing.assert_allclose(values['means']['score'], samples[name].mean(), atol=1e-7, rtol=0)
        for name, stats in report['contrasts'].items():
            if name == 'interaction':
                delta = samples['sg_intent'] - samples['world_inertia'] - (samples['sg_frame'] - samples['world'])
            else:
                new, old = (samples[k] for k in name.split('_vs_'))
                delta = new - old
                if 'rescued' in stats:
                    assert stats['rescued'] == int(((old == 0) & (new > 0)).sum())
                    assert stats['broken'] == int(((old > 0) & (new == 0)).sum())
            np.testing.assert_allclose(stats['delta']['score'], ci(delta), rtol=0, atol=1e-7)
            checks += 1
    result['navtest_checks'] = checks
    for metric in ['no_at_fault_collisions', 'drivable_area_compliance', 'time_to_collision_within_bound']:
        old, new = [column(data[k], metric) < 1 for k in ['world_inertia', 'sg_intent']]
        result[metric] = [int((old & ~new).sum()), int((~old & new).sum())]

    data, group = table('hugsim', 436, 81)
    ci = paired(group)
    h = {}
    for name, rows in data.items():
        hd = column(rows, 'hdscore')
        np.testing.assert_allclose(hd, column(rows, 'rc') * column(rows, 'pdms'), atol=1e-7, rtol=0)
        h[name] = dict(hd=100 * hd.mean(), rc=100 * column(rows, 'rc').mean(),
                       comfort=100 * column(rows, 'c').mean(), collisions=int(column(rows, 'collision').sum()),
                       clean_finish=int(column(rows, 'clean_finish').sum()), steps=int(column(rows, 'steps').sum()),
                       model_s_per_step=column(rows, 'model_s').sum() / column(rows, 'steps').sum(),
                       hd_vs_rl=ci(100 * (hd - column(data['sgdrive'], 'hdscore'))))
    result['hugsim'] = h
    result['history_effect'] = ci(100 * (column(data['compat'], 'hdscore') - column(data['blind'], 'hdscore')))

    data, group = table('navsafe', 280, 105)
    ci = paired(group)
    s = {}
    for name, rows in data.items():
        scores = column(rows, 'driving_score')
        success = column(rows, 'success')
        s[name] = dict(score=scores.mean(), success=int(success.sum()), success_pct=100 * success.mean(),
                       score_vs_rl=ci(scores - column(data['rl'], 'driving_score')))
    result['navsafe'] = s
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    for path in (ROOT / 'implementation').rglob('*.py'):
        compile(path.read_text(), str(path), 'exec')
    summary = compute()
    path = OUT / 'summary.json'
    if sys.argv[1:] == ['--write']:
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    elif sys.argv[1:]:
        raise SystemExit('Usage: python verify.py [--write]')
    else:
        def compare(x, y):
            if isinstance(x, dict):
                assert x.keys() == y.keys()
                for key in x:
                    compare(x[key], y[key])
            else:
                np.testing.assert_allclose(x, y, rtol=0, atol=1e-7)
        compare(summary, json.loads(path.read_text()))
    print('Verified NAVTEST 12146 x 18, HUGSIM 436 x 5, NavSafe 280 x 2,',
          summary['navtest_checks'], 'paired NAVTEST score contrasts.')
