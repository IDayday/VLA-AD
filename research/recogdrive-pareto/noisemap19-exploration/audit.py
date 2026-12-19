"""Read only the archived aggregates. No privileged paths or simulator required."""
import csv
import json
from pathlib import Path

import numpy as np

from signals import binary_grpo, saturated_step

ROOT = Path(__file__).resolve().parents[1] / 'noisemap19-grpo-results'


def rows(name):
    with (ROOT / (name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def one(table, **match):
    r, = [r for r in rows(table) if all(r[k] == v for k, v in match.items())]
    return r


def occupancy(kind, stream, model='C2'):
    r = one('events', kind=kind, fold='all', model=model, stream=stream)
    n, f, s, l, fail, valid, ns, nl, both = (
        int(r[k]) for k in ('n', 'frames', 'S', 'L', 'fail', 'valid_same',
                            'S_frames', 'L_frames', 'both'))
    any_hit = ns + nl - both

    def homogeneous(g):
        # Deliberately counterfactual: NOT the probability under real scene heterogeneity.
        return 1-(1-s/n)**g-(1-l/n)**g+(1-(s+l)/n)**g

    result = dict(frames=f, S_only=ns-both, L_only=nl-both, both=both,
                  neither=f-any_hit, any_hit=any_hit, slot_hits=s+l,
                  repeat_per_hit_frame=(s+l)/any_hit if any_hit else None,
                  failed=fail, passed_outside_gate=n-fail-valid,
                  in_gate_neither=valid-s-l, in_gate=valid,
                  fraction_among_gated=(s+l)/valid if valid else None,
                  homogeneous_16=homogeneous(16), homogeneous_64=homogeneous(64),
                  stratified_16=float(r['chance']))
    if stream != 'deploy':
        q = one("group_opportunity", kind=kind, fold='all', model=model, stream=stream)
        c = int(q['dual']) / int(q['n'])
        result.update(dual_groups=int(q['dual']), groups=int(q['n']), observed=c,
                      opposite_utility=int(q['opposite_utility']),
                      opposite_pdms=int(q['opposite_pdms']),
                      plug_in_relative_variance_floor=(1-c)/c if c else None)
    return result


def steps():
    r = [x for x in rows('step_eval') if x['seed'] != 'all']
    assert len(r) == 8*5*11
    y = {(x['draw'], int(x['seed']), x['arm']): float(x['pdms']) for x in r}
    size = [float(x['l2']) for x in r if x['draw'] == 'first' and x['arm'] != 'noop']
    lo, hi = min(size), max(size)
    ref = saturated_step()
    out = dict(l2_min_max=[lo, hi], sign_norm=ref, relative_range=[lo/ref, hi/ref])
    draws = {(int(x['seed']), x['axis']+x['alpha']): json.loads(x['replicas'])
             for x in rows('tilt_draws')}
    for a, b in [('pair', 'noop'), ('pair', 'iid'), ('iid', 'noop'), ('more', 'noop'),
                 ('positive0.25', 'random0.25'), ('positive0.25', 'positive0.0'),
                 ('positive0.25', 'negative0.25')]:
        result = {}
        if (0, a) in draws:
            diff = np.asarray([draws[i, a] for i in range(8)]) != np.asarray(
                [draws[i, b] for i in range(8)])
            result['changed_of_16_coins'] = int(diff.sum())
            result['changed_of_8_updates'] = int(diff.any(axis=1).sum())
        for draw in ('first', 'all16'):
            d = 100*np.array([y[draw, i, a]-y[draw, i, b] for i in range(8)])
            if (0, a) in draws:
                assert np.allclose(d[~diff.any(axis=1)], 0, atol=1e-8)
            result[draw] = dict(mean_PDMS_points=float(d.mean()),
                                positive=int((d > 1e-9).sum()), negative=int((d < -1e-9).sum()),
                                tied=int((abs(d) <= 1e-9).sum()))
        out[a+'_minus_'+b] = result
    return out


def history():
    path = ROOT.parent / "results" / "pretraining.csv"
    with path.open(newline="") as f:
        data = {(r["arm"], int(r["step"])): float(r["PDMS"]) for r in csv.DictReader(f)}
    out = {}
    for a, b in (("C1", "C0"), ("C3", "C2")):
        t = sorted(i for m, i in data if m == a and (b, i) in data)
        diff = [data[a,i]-data[b,i] for i in t]
        area = sum((y-x)*(u+v)/2 for x,y,u,v in zip(t,t[1:],diff,diff[1:]))
        out[a+"_minus_"+b] = dict(steps=t, delta_PDMS=diff,
                                   trapezoid_avg_observed_only=area/(t[-1]-t[0]))
    return out


def summary():
    occupancy_by_stream = {m+'_'+k+'_'+s: occupancy(k, s, m)
                           for m in ('C2', 'IL') for k in ('witness', 'speed')
                           for s in ('train', 'new', 'deploy')}
    controls = {}
    for a in ('16x1', '8x2', '8+4x2', 'dense', 'ends'):
        x = one('fresh_execution', code='u', method=a, target='both')
        v = one('range_pairs', metric='first', arm='u'+a, base='u16x1')
        controls[a] = dict(first=float(x['mean']), execution_variance=float(x['variance']),
                           gate_first=float(x['pass_first']), delta_vs_16x1=float(v['mean']),
                           delta_interval=[float(v['lo']), float(v['hi'])])
    return dict(history=history(), events=occupancy_by_stream, updates=steps(), search=controls,
                binary_toy=[binary_grpo(p) for p in (0.5, .1, .01, .001, .0001)])


if __name__ == '__main__':
    print(json.dumps(summary(), indent=2, allow_nan=False))
