"""Read-only geometric verification of the frozen dimension controls.

No scoring, fitting, queue changes or model updates. The small audit receipt is
the only output; accepted experiment identities remain unchanged.
"""
from pathlib import Path
import datetime
import hashlib
import json
import pickle

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def verified(ref):
    path = Path(ref['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256'], path
    return path


def main():
    base = read(ROOT / 'resources/NEW_BASELINE.json')
    source = pickle.loads(verified(read(verified(base['fit']))['artifact']).read_bytes())
    pair = read(verified(base['pairs']))
    arrays = np.load(verified(pair['artifact']))
    first = arrays['base'].astype(np.float64)
    second = arrays['teacher'].astype(np.float64)
    labels = source['cluster']['labels']
    order = read(verified(base['selection']))['permutations']['-1']
    cfg = read(verified(base['config']))
    original_delta = np.load(cfg['delta_path'], mmap_mode='r')[0].astype(np.float64)
    assert original_delta.shape == (33, 384)
    source_basis = source['basis']
    source_rms = np.sqrt(np.square(original_delta[1:]).mean(axis=1))
    manifest=read(ROOT/'resources/DIMENSION123_LIBRARY_V1.json')
    graph=dict(models=[dict(kind='A2_DIMENSION',dimension=read(p)['dimension'],config=None,library=dict(path=p,sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())) for p in manifest['libraries']])
    rows = []
    for model in graph['models']:
        if model['kind'] != 'A2_DIMENSION':
            continue
        library = read(verified(model['library']))
        bank = np.load(verified(library['artifact']))
        basis = bank['basis']
        assert np.array_equal(bank['labels'], labels)
        assert np.array_equal(bank['original_labels'], labels)
        assert np.array_equal(bank['canonical'], order)
        assert np.array_equal(bank['teacher_permutation'], np.arange(len(first)))
        assert library['D0'] == base['D0'] and library['dose'] == base['dose']
        assert basis.shape == (384, model['dimension'])
        assert np.max(abs(basis.T @ basis - np.eye(basis.shape[1]))) < 1e-8
        if model['dimension'] == 384:
            assert np.array_equal(basis, np.eye(384))
        else:
            left = basis if model['dimension'] < 48 else basis[:, :48]
            right = source_basis[:, :left.shape[1]]
            assert np.max(abs(left @ left.T - right @ right.T)) < 1e-8
        f, s = first @ basis, second @ basis
        expected = [np.zeros(384)]
        for k in order:
            ix = np.flatnonzero(labels == k)
            delta = s[ix] - f[ix]
            unit = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
            mean = unit.mean(axis=0)
            q = mean / max(float(np.linalg.norm(mean)), 1e-12) * base['D0'] * np.sqrt(384.)
            shift = (2 * q) @ basis.T
            shift *= min(1., 2 * base['D0'] / max(float(np.sqrt(np.square(shift).mean())), 1e-20))
            expected.append(base['dose'] * shift)
        expected = np.stack(expected).astype(np.float32)
        actual = bank['delta']
        assert np.array_equal(expected, actual), model['dimension']
        actual = actual.astype(np.float64)
        rms = np.sqrt(np.square(actual[1:]).mean(axis=1))
        assert np.all((rms < 1e-10) | (abs(rms - source_rms) < 1e-7))
        cos = np.sum(actual[1:] * original_delta[1:], axis=1)
        cos /= np.maximum(np.linalg.norm(actual[1:], axis=1) * np.linalg.norm(original_delta[1:], axis=1),1e-30)
        angles = np.degrees(np.arccos(np.clip(cos, -1., 1.)))
        rows.append(dict(
            dimension=model['dimension'], library=model['library'],
            unique_float32_biases_including_Base=int(len(np.unique(bank['delta'],axis=0))),
            zero_biases_including_Base=int(np.sum(np.linalg.norm(bank['delta'],axis=1)<1e-10)),
            same_2386_pairs_and_32_cluster_members=True,
            exact_canonical_order_and_pair_identity=True,
            nested_original_SVD_or_identity_full_space=True,
            fixed_center_rule_replay_float32_bit_exact=True,
            maximum_RMS_difference_from_main=float(np.max(abs(rms - source_rms))),
            corresponding_direction_cosine=dict(min=float(cos.min()), median=float(np.median(cos)), max=float(cos.max())),
            corresponding_direction_angle_degrees=dict(min=float(angles.min()), median=float(np.median(angles)), max=float(angles.max())),
            all_32_corresponding_cosines=cos.tolist(),
        ))
    assert len(rows) == 3
    output = dict(
        status='PASS_DIMENSION_CONTROLS_MEMBERSHIP_SVD_AMPLITUDE_AND_PHYSICAL_RULE',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), rows=rows,
        no_new_training_or_candidate_feedback=True, not_a_PDMS_result=True,
        interpretation='Direction similarity characterizes the size of this particular fixed-bias intervention change; it does not establish outcome similarity or high-dimensional conditional-model generalization.',
    )
    path = ROOT / 'resources/progress_reviews/DIMENSION123_PHYSICAL_CONTROLS_V1.json'
    with path.open('x') as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(json.dumps(dict(status=output['status'], rows=[{k: v for k, v in row.items() if k in ['dimension', 'maximum_RMS_difference_from_main', 'corresponding_direction_cosine', 'corresponding_direction_angle_degrees']} for row in rows]), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
