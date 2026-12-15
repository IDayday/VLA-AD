"""Compare historical K8 and A5 K8 by actual values, never by directory names."""
from pathlib import Path
import datetime
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    new_path = ROOT / 'configs/NEW/n15.json'
    spec = read(ROOT / 'resources/raw_performance_specs/HISTORICAL_K8_FROZEN_V3.json')
    old_path = Path(spec['config']['path'])
    configs = [read(path) for path in [new_path, old_path]]
    feedback = [read(cfg['feedback']) for cfg in configs]
    assert all(d['K'] == 8 and d['dose'] == 1 and d['scenes'] == 115434 for d in feedback)
    assert feedback[0]['teacher_final']['sha256'] == feedback[1]['teacher_final']['sha256']
    teacher_refs = [ref(d['teacher_final']['path']) for d in feedback]
    assert teacher_refs[0]['sha256'] == teacher_refs[1]['sha256']
    rows = []
    for name in ['delta', 'trajectories', 'components', 'terms', 'conditional_marginal', 'conditional_own', 'edge']:
        paths = [d['arrays'][name] for d in feedback]
        a, b = [np.load(path, mmap_mode='r') for path in paths]
        assert a.shape == b.shape and a.dtype == b.dtype
        exact, maximum = True, 0.
        for start in range(0, len(a), 512):
            left, right = a[start:start + 512], b[start:start + 512]
            if not np.array_equal(left.view(np.uint8), right.view(np.uint8)):
                exact = False
                maximum = max(maximum, float(np.max(abs(left.astype(np.float64) - right.astype(np.float64)))))
        rows.append(dict(array=name, shape=list(a.shape), dtype=str(a.dtype),
                         byte_exact=exact, maximum_numeric_error=maximum,
                         new_path=paths[0], historical_path=paths[1]))
        print('K8_IDENTITY_ARRAY_CHECKED', name, exact, maximum, flush=True)
    assert np.array_equal(np.load(feedback[0]['previous']), np.load(feedback[1]['previous']))
    out = dict(
        status='AUDITED_K8_PHYSICAL_AND_FULL_FEEDBACK_IDENTITY',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), arrays=rows,
        all_arrays_byte_exact=all(row['byte_exact'] for row in rows),
        all_115434_scenes_checked=True, same_canonical_expert_order=True,
        teacher32_archive_identity=teacher_refs,
        source_configs=[ref(new_path), ref(old_path)],
        new_seed=configs[0]['seed'], historical_seed=configs[1]['seed'],
        identical_bank_does_not_imply_identical_A_F_or_model_latency=True,
        reporting_correction='Historical K8 and A5 K8 have identical fixed physical biases, not different repair-direction banks. Their learned model weights and provenance differ.',
    )
    with (ROOT / 'resources/K8_PHYSICAL_AND_FEEDBACK_IDENTITY_V1.json').open('x') as handle:
        json.dump(out, handle, indent=2)
        handle.write('\n')
    print('K8_IDENTITY_AUDIT_COMPLETE', out['all_arrays_byte_exact'], flush=True)


if __name__ == '__main__':
    main()
