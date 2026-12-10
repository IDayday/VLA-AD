#!/usr/bin/env python3
"""Paired native single-frame dev metrics with source-log cluster bootstrap."""
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
D = R / 'paired_recovery_20261208/auxiliary_label_audit/logged_actor_scorer_smoke/bounded_4gpu_pair_20261209/dev_evaluation'
summary = {'state': 'passed', 'datasets': {}, 'bootstrap_draws': 5000,
           'scope': 'fixed generated candidates and native single-frame labels; no EC, no closed loop; source model exposure unknown'}
for dataset, expected in [('real', 251), ('recovery', 512)]:
    results = {}
    for condition in ('control', 'actor'):
        x = json.loads((D / f'{dataset}_{condition}/predictions.json').read_text())
        if x['state'] != 'passed' or x['dataset'] != dataset or x['smoke'] or x['states'] != expected:
            raise ValueError('incomplete or mismatched predictions')
        results[condition] = {r['token']: r for r in x['records']}
        if len(results[condition]) != expected:
            raise ValueError('duplicate or missing tokens')
    if results['control'].keys() != results['actor'].keys():
        raise ValueError('different tokens')
    pairs = [(results['control'][t], results['actor'][t]) for t in sorted(results['control'])]
    if any(a['source_log'] != b['source_log'] or a['candidate_sha256'] != b['candidate_sha256']
           or a['oracle_quality'] != b['oracle_quality'] for a, b in pairs):
        raise ValueError('paired source, candidate, or label mismatch')
    logs, ids = np.unique([a['source_log'] for a, _ in pairs], return_inverse=True)
    counts = np.bincount(ids)
    rng = np.random.default_rng(42)
    draw = rng.integers(0, len(logs), size=(5000, len(logs)))
    metrics = {}
    for key in ('selected_quality', 'selected_safe', 'missed_good', 'missed_safe'):
        a = np.array([x[key] for x, _ in pairs], dtype=float)
        b = np.array([x[key] for _, x in pairs], dtype=float)
        diff = b - a
        sums = np.bincount(ids, weights=diff)
        boots = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
        metrics[key] = {'control': float(a.mean()), 'actor': float(b.mean()),
                        'actor_minus_control': float(diff.mean()),
                        'cluster_bootstrap_95': np.quantile(boots, [.025, .975]).tolist()}
    summary['datasets'][dataset] = {'states': expected, 'source_logs': len(logs),
        'changed_selection': sum(a['selected_index'] != b['selected_index'] for a, b in pairs),
        'oracle_quality': float(np.mean([a['oracle_quality'] for a, _ in pairs])), 'metrics': metrics}
(D / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
