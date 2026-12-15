"""Read sealed inputs and report post-hoc reviewer diagnostics without fitting any model."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read(relative_path):
    return json.loads((ROOT / relative_path).read_text())


def auc(labels, score):
    if not labels.any() or labels.all():
        return np.nan
    diff = score[labels, None] - score[~labels][None, :]
    return np.mean((diff > 0) + 0.5 * (diff == 0))


def cluster_mean(series, groups):
    valid = np.isfinite(series)
    vals, group = series[valid], groups[valid]
    unique = np.unique(group)
    sums = np.array([[vals[group == g].sum(), (group == g).sum()] for g in unique])
    picks = np.random.default_rng(4261).integers(len(unique), size=(5000, len(unique)))
    totals = sums[picks].sum(axis=1)
    return dict(mean=float(vals.mean()), scenes=len(vals), drives=len(unique),
                ci95=np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist())


def symbolic():
    counts = defaultdict(Counter)
    groups = defaultdict(set)
    truth_by_panel = {
        p: np.load(ROOT / 'motion-label-transport' / p / 'verified-contacts.npz')
        for p in ('blind54', 'crossing')
    }
    for case in sorted((ROOT / 'motion-symbolic/full').glob('*.json')):
        row = json.loads(case.read_text())
        gold = truth_by_panel[row['panel']]
        assert str(gold['id'][row['idx']]) == row['id']
        groups[row['panel']].add(row['group'])
        for cell in row['cells']:
            if cell['a'] >= 7:
                continue
            family = 'direct' if cell['name'] in ('il_native', 'rl_native') else 'retimed'
            categories = counts[family]
            value = int(gold['actual'][row['idx'], cell['w'], cell['a']])
            categories['total'] += 1
            categories['true_hit' if value == 1 else 'true_clear'] += 1
            if cell['pred']:
                categories['proven_hit' if cell['pred'] == 1 else 'proven_clear'] += 1
                categories['wrong'] += int(cell['pred'] != value)
            else:
                assert cell['status'] == 'opposed_witnesses'
                categories['opposed_witnesses'] += 1
    return dict(families=counts, pooled_reconstruction_count=len(set.union(*groups.values())),
                panel_reconstructions={k: len(v) for k, v in groups.items()})


def natural():
    scores = np.load(ROOT / 'natural-sparse-student/predictions.npz')
    outcomes = read('natural-observed-prior/student-targets.json')
    assert outcomes['action_order'] == list(scores['names'])
    table = {r['token']: r for r in outcomes['rows']}
    target = np.array([table[t]['contact'] for t in scores['ids']], dtype=bool)
    groups = scores['groups']
    assert np.array_equal(groups, [table[t]['session'] for t in scores['ids']])
    method = list(scores['methods'])
    rich = scores['risk'][:, method.index('four_plus_cert')]
    four = scores['risk'][:, method.index('four')]

    # The static baseline uses no test features or outcomes. Each probe's training
    # prevalence is transferred to its mixes in proportion to the fixed coefficient.
    training = read('natural-actor-transfer/target-truth.json')
    train = training['rows']
    assert not set(groups).intersection(r['session'] for r in train)
    assert len(train) == 96 and training['action_order'][7:11] == list(scores['names'][7:11])
    rates = np.array([r['contact'][7:11] for r in train], dtype=float).mean(axis=0)
    fixed_recipe = np.zeros(23)
    for i, name in enumerate(scores['names'][11:], start=11):
        prefix, weight = name.rsplit('_lambda', 1)
        fixed_recipe[i] = int(weight) / 100 * rates[list(scores['names'][7:11]).index(prefix)]
    recipe = np.broadcast_to(fixed_recipe, rich.shape)
    result = {}
    for label, ix in (('all19', np.r_[0:7, 11:23]), ('native_and_retimed7', np.arange(7)),
                      ('mixed12', np.arange(11, 23))):
        per_method = {name: np.array([auc(t[ix], s[ix]) for t, s in zip(target, values)])
                      for name, values in [('four', four), ('four_plus_cert', rich), ('recipe_only', recipe)]}
        diff = per_method['four_plus_cert'] - per_method['four']
        result[label] = {name: cluster_mean(s, groups) for name, s in per_method.items()}
        result[label]['four_plus_cert_minus_four'] = {
            **cluster_mean(diff, groups), 'improved': int((diff > 1e-12).sum()),
            'unchanged': int((abs(diff) <= 1e-12).sum()), 'worse': int((diff < -1e-12).sum())}
        result[label]['four_plus_cert_minus_recipe'] = cluster_mean(
            per_method['four_plus_cert'] - per_method['recipe_only'], groups)
    return dict(train_probe_prevalences=rates.tolist(), sparse_paid_train_labels=4 * len(train), results=result)


def native_single_bit():
    label_rows = read('world-bit-transport/qwen5/label-parity.json')
    skipped = [r for r in label_rows if r['shared_label_source'] != 'native_query']
    rows = read('world-bit-transport/qwen5/acceptance.json')['rows']
    comps = ('independent_fixed', 'shared_fixed', 'independent_safe_first', 'shared_safe_first')
    return dict(inferred_true_failures=sum(r['exhaustive'] for r in skipped), inferred=len(skipped),
                inferred_by_action=dict(Counter(r['action'] for r in skipped)),
                reference_failures=sum(r['exhaustive'] for r in label_rows),
                transcript_replay={k: sum(r['frozen_offline_count_ablations'][k]['virtual_calls'] for r in rows)
                                   for k in comps})


if __name__ == '__main__':
    print(json.dumps(dict(symbolic=symbolic(), natural=natural(), native_single_bit=native_single_bit()),
                     ensure_ascii=False, indent=2))
