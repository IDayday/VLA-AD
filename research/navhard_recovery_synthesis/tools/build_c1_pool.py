"""Construct paired finite-support allocation blocks, without fitting a policy.

Uses independently qualified TRAIN labels only. Candidate outcomes from FPD
are not consulted for admission or E/U allocation. A resulting pool is not a
formal experiment freeze; the training protocol must separately bind its hash.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

from c1_data_contract import (ROOT, IDENTITY, file_ref, sha256, keyed, load_input_manifest,
                              verify_ref, verify_cached_identity, train_session, RELEASE_SHA256)
from label_fpd_cache import SAFETY, HEADS
import numpy as np
import torch

SEEDS = [20261201, 20261202, 20261203]
UNIFORM_SEEDS = [20261211, 20261212, 20261213]


def validate_payload(record, cached, labels_summary_path, manifest_sha=None):
    identity = IDENTITY if manifest_sha is not None else [k for k in IDENTITY if k != 'noise_token']
    assert all(record[k] == cached[k] for k in identity)
    assert record['path'] == cached['path']
    assert Path(record['path']).name == record['key'] + '.pt'
    assert record['research_split'] == 'train' and train_session(record['parent_session'])
    label_path = labels_summary_path.parent / (record['key'] + '_labels.npz')
    item_path = labels_summary_path.parent / (record['key'] + '.json')
    assert Path(record['label_path']).resolve() == label_path.resolve()
    item = json.loads(item_path.read_text())
    assert item['status'] == 'passed' and all(item[k] == record[k] for k in identity)
    assert item['path'] == record['path'] and item['label_path'] == record['label_path']
    assert item['context_path'] == record['context_path']
    cache_ref, label_ref = file_ref(record['path']), file_ref(label_path)
    if manifest_sha is not None:
        assert record['sha256'] == cached['sha256'] == item['sha256'] == cache_ref['sha256']
        assert record['label_sha256'] == item['label_sha256'] == label_ref['sha256']
        assert record['input_manifest_sha256'] == item['input_manifest_sha256'] == manifest_sha
    data = torch.load(record['path'], map_location='cpu', weights_only=False)
    embedded_identity = identity if manifest_sha is not None else [k for k in identity if k != 'key']
    assert all(data[k] == record[k] for k in embedded_identity)
    if manifest_sha is None:
        assert record['key'] == data['scene_id'] + '_nominal' and data['source_kind'] == 'nominal'
    if manifest_sha is not None:
        verify_cached_identity(record, data, manifest_sha)
    assert data['proposals'].shape == (1, 64, 8, 3) and data['scene_features'].shape == (1, 64, 256)
    assert data['ego_status'].shape == (1, 4, 11)
    assert all(torch.isfinite(data[k]).all() for k in ['proposals', 'scene_features', 'ego_status'])
    labels = np.load(label_path)
    assert list(labels['head_metrics']) == HEADS and labels['labels'].shape == (64, 6)
    assert np.isfinite(labels['labels']).all() and (labels['labels'] >= 0).all() and (labels['labels'] <= 1).all()
    expected = np.asarray([[m[h] for h in HEADS] for m in item['raw_replay_metrics'][:64]], dtype=np.float32)
    assert np.array_equal(labels['labels'], expected), 'Label values differ from their state-bound native raw scores'
    return {'cache': cache_ref, 'labels': label_ref, 'producer_item': file_ref(item_path)}


def support(row):
    q = keyed(json.loads(Path(row['qualification_summary']['path']).read_text())['records'])[row['key']]
    grid, metrics = q['grid'], q['grid_metrics']
    assert len(grid) == len(metrics) == 35
    expected = {(lat, speed) for lat in [0., -1.5, -1., -.5, .5, 1., 1.5]
                for speed in [.2, .4, .6, .8, 1.]}
    assert {(g['lateral_offset_m'], g['speed_limit_fraction']) for g in grid} == expected
    feasible = [all(m[h] >= 1 - 1e-8 for h in SAFETY) and m['ego_progress'] >= .5 for m in metrics]
    assert all(all(math.isfinite(v) for v in m.values()) for m in metrics)
    fraction = sum(feasible) / 35
    assert abs(fraction - q['finite_grid_feasible_fraction']) < 1e-12 and fraction > 0
    coarse = [i for i, g in enumerate(grid) if g['lateral_offset_m'] in [0., -1., 1.]
              and g['speed_limit_fraction'] in [.2, .6, 1.]]
    assert len(coarse) == 9
    return {'fine_count': sum(feasible), 'fine_total': 35, 'fine_fraction': fraction,
            'coarse_count': sum(feasible[i] for i in coarse), 'coarse_total': 9,
            'coarse_fraction': sum(feasible[i] for i in coarse) / 9}


def load_bundle(path):
    new = json.loads(path.read_text())
    assert new['schema'] == 'c1_native_labels_v1' and new['status'] == 'passed' and not new['failures']
    assert new['test_data_used'] is False and new['selection_performed'] is False
    assert new['release_checkpoint_sha256'] == RELEASE_SHA256
    manifest = load_input_manifest(new['source_manifest'])
    assert sha256(new['source_manifest']) == new['input_manifest_sha256']
    verify_ref({'path': new['source_cache_summary'], 'sha256': new['source_cache_sha256']})
    new_cache = json.loads(Path(new['source_cache_summary']).read_text())
    assert new_cache['status'] == 'passed' and new_cache['schema'] == 'c1_frozen_cache_v1'
    assert new_cache['input_manifest_sha256'] == new['input_manifest_sha256']
    assert new_cache['release_checkpoint_sha256'] == RELEASE_SHA256
    assert new_cache['test_data_used'] is False and new_cache['optimizer_updates'] == 0
    rows, labels = keyed(manifest['records']), keyed(new['records'])
    new_cached = keyed(new_cache['records'])
    assert rows.keys() == labels.keys() == new_cached.keys()
    assert new['head_metric_order'] == HEADS
    return {'rows': rows, 'labels': labels, 'cached': new_cached,
            'labels_path': path, 'manifest_sha': new['input_manifest_sha256'],
            'refs': {'labels': file_ref(path), 'cache': file_ref(new['source_cache_summary']),
                     'manifest': file_ref(new['source_manifest'])}}


def select_parents(blocks, limit=64):
    """Prospective session round-robin; hash order never uses learner outcomes."""
    parents = {}
    for block in blocks:
        sid, session = block['scene_id'], block['parent_session']
        assert parents.setdefault(sid, session) == session
    queues = collections.defaultdict(list)
    for sid, session in parents.items():
        queues[session].append(sid)
    salt = 'c1-parent-v1:'
    for session in queues:
        queues[session].sort(key=lambda sid: (hashlib.sha256((salt + sid).encode()).hexdigest(), sid))
    order = []
    for i in range(max(map(len, queues.values()), default=0)):
        for session in sorted(queues):
            if i < len(queues[session]):
                order.append(queues[session][i])
    selected = order[:limit]
    counts = collections.Counter(parents[sid] for sid in selected)
    return selected, {'parent_limit': limit, 'block_limit': 2 * limit,
        'hash_rule': 'sha256(' + repr(salt) + ' + scene_id)', 'session_order': sorted(queues),
        'eligible_parent_order': order, 'selected_parent_order': selected,
        'truncated_parents': order[limit:], 'selected_parent_session_counts': dict(counts),
        'maximum_session_parent_fraction': max(counts.values(), default=0) / max(1, len(selected)),
        'selection_uses_learner_outcomes': False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--new-labels-summary', type=Path, action='append', required=True,
                   help='Repeat for disjoint, separately sealed acquisition batches')
    p.add_argument('--rehearsal-labels-summary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert not args.output.exists()
    paths = sorted({p.resolve() for p in args.new_labels_summary})
    assert len(paths) == len(args.new_labels_summary), 'Duplicate labels summary'
    bundles = [load_bundle(path) for path in paths]
    rows, labels, new_cached, provenance = {}, {}, {}, {}
    for bundle in bundles:
        assert not (rows.keys() & bundle['rows'].keys()), 'Duplicate state across batches'
        rows.update(bundle['rows']); labels.update(bundle['labels']); new_cached.update(bundle['cached'])
        provenance.update({key: bundle for key in bundle['rows']})
    legacy = json.loads(args.rehearsal_labels_summary.read_text())
    assert legacy['status'] == 'passed' and not legacy['failures'] and legacy['test_data_used'] is False
    assert legacy['complete_cohort'] and legacy['coverage_scope'] == 'full' and legacy['requested_records'] == 978
    assert legacy['head_metric_order'] == HEADS
    assert len(keyed(legacy['records'])) == 978
    cohort = json.loads(Path(legacy['source_cohort']).read_text())
    assert cohort['test_data_used'] is False and cohort['cohort_rows'] == 489
    cohort_rows = {r['scene_id']: r for r in cohort['rows']}
    assert len(cohort_rows) == 489
    legacy_cache = json.loads(Path(legacy['source_cache']).read_text())
    assert legacy_cache['status'] == 'passed' and legacy_cache['test_data_used'] is False
    assert legacy_cache['optimizer_updates'] == 0
    legacy_cached = keyed(legacy_cache['records'])
    assert len(legacy_cached) == 978
    allowed = set(legacy['qualified_train_pair_ids'])
    rehearsal = sorted([r for r in legacy['records'] if r['scene_id'] in allowed
                        and r['research_split'] == 'train' and r['source_kind'] == 'nominal'], key=lambda r: r['key'])
    assert len(rehearsal) == len(allowed) == 348
    assert {r['scene_id'] for r in rehearsal} == allowed
    assert {r['key'] for r in rehearsal} == {sid + '_nominal' for sid in allowed}
    records = {}
    for record in rehearsal:
        assert record['status'] == 'passed' and record['teacher_passes_raw_safety']
        original = cohort_rows[record['scene_id']]
        assert original['source_split'] == 'navtrain' and original['research_split'] == 'train'
        assert record['parent_session'] == original['parent_session']
        assert record['token'] == original['nominal_token'] and record['stage_id'] == 0
        payload = validate_payload(record, legacy_cached[record['key']], args.rehearsal_labels_summary)
        records[record['key']] = {'format': 'legacy_qualified_nominal', 'identity': record,
                                 **payload}
    for key, row in rows.items():
        record = labels[key]
        assert all(record[k] == row[k] for k in IDENTITY)
        assert record['teacher_passes_raw_safety_and_progress'] and record['status'] == 'passed'
        assert key not in records
        bundle = provenance[key]
        payload = validate_payload(record, new_cached[key], bundle['labels_path'], bundle['manifest_sha'])
        records[key] = {'format': 'c1_qualified_state', 'identity': record,
                        'input_manifest': bundle['refs']['manifest'], **payload}
    parents = {}
    for row in rows.values():
        k = (row['source_kind'], row['lateral_offset_m'])
        parent = parents.setdefault(row['scene_id'], {})
        assert k not in parent, 'Duplicate condition within parent'
        parent[k] = row
    blocks, excluded = [], []
    for sid, states in sorted(parents.items()):
        for amplitude in [.5, 1.]:
            needed = [('source_real', 0.), ('zero_render', 0.),
                      ('shifted_render', -amplitude), ('shifted_render', amplitude)]
            if not all(k in states for k in needed):
                excluded.append({'scene_id': sid, 'amplitude_m': amplitude, 'reason': 'missing_exact_qualified_condition'})
                continue
            real, zero, minus, plus = [states[k] for k in needed]
            assert len({r['parent_session'] for r in [real, zero, minus, plus]}) == 1
            sm, sp = support(minus), support(plus)
            if sm['fine_count'] == sp['fine_count']:
                excluded.append({'scene_id': sid, 'amplitude_m': amplitude, 'reason': 'tied_independent_fine_support',
                                 'minus_support': sm, 'plus_support': sp})
                continue
            edge = minus if sm['fine_count'] < sp['fine_count'] else plus
            fine_sign = np.sign(sm['fine_fraction'] - sp['fine_fraction'])
            coarse_sign = np.sign(sm['coarse_fraction'] - sp['coarse_fraction'])
            blocks.append({'id': sid + '__amplitude_' + str(amplitude), 'scene_id': sid,
                'parent_session': real['parent_session'], 'amplitude_m': amplitude,
                'R': real['key'], 'Z': zero['key'], 'minus': minus['key'], 'plus': plus['key'], 'E': edge['key'],
                'minus_support': sm, 'plus_support': sp,
                'coarse_ranking': 'tie' if coarse_sign == 0 else ('same' if coarse_sign == fine_sign else 'reversed')})
    assert blocks, 'No non-tied, independently qualified same-parent/amplitude block'
    selected_parents, selection = select_parents(blocks)
    excluded.extend({'scene_id': b['scene_id'], 'amplitude_m': b['amplitude_m'],
                     'reason': 'prospective_parent_budget_truncation'}
                    for b in blocks if b['scene_id'] not in selected_parents)
    rank = {sid: i for i, sid in enumerate(selected_parents)}
    blocks = sorted([b for b in blocks if b['scene_id'] in rank],
                    key=lambda b: (rank[b['scene_id']], b['amplitude_m']))
    replicates = []
    for seed, uniform_seed in zip(SEEDS, UNIFORM_SEEDS):
        draws = np.random.default_rng(uniform_seed).integers(0, 2, len(blocks)).tolist()
        arms = {arm: [b[arm] for b in blocks] for arm in ['R', 'Z', 'E']}
        arms['U'] = [b['plus' if draw else 'minus'] for b, draw in zip(blocks, draws)]
        replicates.append({'seed': seed, 'uniform_seed': uniform_seed, 'uniform_plus_draws': draws,
                           'arms': arms, 'E_U_overlap_blocks': sum(e == u for e, u in zip(arms['E'], arms['U']))})
    pool = {'schema': 'c1_fixed_scorer_pool_v2', 'status': 'complete_finite_candidate_pool',
        'formal_training_approved': False, 'test_data_used': False, 'learner_outcomes_used_for_selection': False,
        'new_sources': [b['refs'] for b in bundles], 'rehearsal_labels': file_ref(args.rehearsal_labels_summary),
        'legacy_cohort': file_ref(legacy['source_cohort']), 'legacy_cache': file_ref(legacy['source_cache']),
        'records': records, 'blocks': blocks, 'parent_selection': selection,
        'excluded_blocks': excluded, 'replicates': replicates, 'rehearsal_keys': [r['key'] for r in rehearsal],
        'unique_parent_count': len({b['scene_id'] for b in blocks}),
        'parent_sessions': sorted({b['parent_session'] for b in blocks}),
        'scope': 'Candidate finite TRAIN allocation pool. R/Z repeated across amplitudes count as exposures, not new unique states; E/U may overlap.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pool, indent=2))
    print(json.dumps({'blocks': len(blocks), 'parents': pool['unique_parent_count'],
                      'sessions': len(pool['parent_sessions']), 'rehearsal': len(rehearsal),
                      'formal_training_approved': False, 'output': str(args.output)}))


if __name__ == '__main__':
    main()
