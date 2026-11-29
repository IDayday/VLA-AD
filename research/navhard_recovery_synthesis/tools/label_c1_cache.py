"""Native TRAIN labels for the exact qualified C1 cached states, without selection."""
import argparse
import concurrent.futures as cf
import json
import pickle
import time
import traceback
from pathlib import Path

from c1_data_contract import (load_input_manifest, sha256, verify_ref, keyed, IDENTITY,
                              verify_cached_identity, RELEASE_SHA256)
from qualify_geometry import score
from score_recovery import score_pool
from label_fpd_cache import HEADS, SAFETY, atomic_json
import numpy as np
import torch


def label_one(job):
    record, row, manifest_sha, output = job
    output = Path(output)
    start = time.monotonic()
    try:
        assert all(record[k] == row[k] for k in IDENTITY), 'Cache-summary identity differs from manifest'
        verify_ref({'path': record['path'], 'sha256': record['sha256']})
        data = torch.load(record['path'], map_location='cpu', weights_only=False)
        verify_cached_identity(row, data, manifest_sha)
        verify_cached_identity(record, data, manifest_sha)
        cache = pickle.load(open(row['context_path'], 'rb'))
        teacher = np.load(row['teacher_path'])['teacher']
        proposals, selected = data['proposals'][0].float().numpy(), data['selected'][0].float().numpy()
        assert proposals.shape == (64, 8, 3) and selected.shape == teacher.shape == (8, 3)
        assert np.isfinite(proposals).all() and np.isfinite(selected).all() and np.isfinite(teacher).all()
        pool = np.concatenate([proposals, selected[None], teacher[None]], axis=0)
        replay = score_pool(cache, pool)
        # Check scalar native parity in each new state; human filtering remains
        # explicitly disabled, including source-real controls.
        selected_scalar, teacher_scalar = score(cache, selected, False), score(cache, teacher, False)
        error = max(abs(replay[i][k] - scalar[k]) for i, scalar in
                    [(64, selected_scalar), (65, teacher_scalar)] for k in scalar)
        assert error < 1e-7
        assert all(teacher_scalar[h] >= 1 - 1e-8 for h in SAFETY) and teacher_scalar['ego_progress'] >= 0.5
        labels = np.asarray([[m[h] for h in HEADS] for m in replay[:64]], dtype=np.float32)
        assert labels.shape == (64, 6) and np.isfinite(labels).all()
        assert (labels >= 0).all() and (labels <= 1).all()
        target = output / (record['key'] + '_labels.npz')
        np.savez_compressed(target, labels=labels, teacher=teacher, head_metrics=np.asarray(HEADS))
        result = dict(record, status='passed', label_path=str(target), label_sha256=sha256(target),
            context_path=row['context_path'], teacher_passes_raw_safety_and_progress=True,
            scalar_native_max_error=error, raw_replay_metrics=replay,
            input_manifest_sha256=manifest_sha, release_checkpoint_sha256=RELEASE_SHA256,
            human_penalty_filter=False, label_mapping={'comfort': 'history_comfort'},
            seconds=time.monotonic()-start)
    except Exception:
        result = dict(record, status='failed', traceback=traceback.format_exc())
    atomic_json(output / (record['key'] + '.json'), result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--cache-summary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    assert 1 <= args.workers <= 8
    torch.set_num_threads(1)
    manifest = load_input_manifest(args.manifest)
    manifest_sha = sha256(args.manifest)
    cache = json.loads(args.cache_summary.read_text())
    assert cache['schema'] == 'c1_frozen_cache_v1' and cache['status'] == 'passed'
    assert cache['test_data_used'] is False and cache['optimizer_updates'] == 0
    assert cache['input_manifest_sha256'] == manifest_sha and cache['release_checkpoint_sha256'] == RELEASE_SHA256
    rows, cached = keyed(manifest['records']), keyed(cache['records'])
    assert rows.keys() == cached.keys(), 'Missing or extra cached state'
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    jobs = [(cached[k], rows[k], manifest_sha, str(args.output)) for k in sorted(rows)]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(label_one, jobs))
    failures = [r['key'] for r in results if r['status'] != 'passed']
    report = {'schema': 'c1_native_labels_v1', 'status': 'failed' if failures else 'passed',
        'source_manifest': str(args.manifest), 'input_manifest_sha256': manifest_sha,
        'source_cache_summary': str(args.cache_summary), 'source_cache_sha256': sha256(args.cache_summary),
        'release_checkpoint_sha256': RELEASE_SHA256, 'failures': failures,
        'records': [{k: v for k, v in r.items() if k != 'raw_replay_metrics'} for r in results],
        'head_metric_order': HEADS, 'test_data_used': False, 'gpu_hours': 0,
        'selection_performed': False, 'seconds': time.monotonic()-started,
        'scope': 'Native one-frame TRAIN proposal labels; not official two-stage EPDMS or a training-run approval'}
    atomic_json(args.output / 'summary.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}), flush=True)
    assert not failures, 'Incomplete labels; inspect item failures, never aggregate partial success'


if __name__ == '__main__':
    main()
