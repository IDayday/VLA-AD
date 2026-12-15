"""Read-only, per-cluster audit of the matched space fitting diagnostics.

Only writes new audit artifacts; never changes proposals, queue tasks or labels.
These feature-space errors are not actual trajectory PDMS.
"""
from b13_common import *
import csv
import pickle
import numpy as np


def main():
    base = ROOT / 'stage3c_space_end_to_end'
    output = base / 'generalization_audit_v1'
    assert not (output / 'COMPLETE.json').exists()
    pack = read(base / 'PAIRS.json')
    arrays = np.load(pack['artifact']['path'])
    rows, sources = [], []
    for name, rank in [('D48', 48), ('SPACE_D64', 64), ('SPACE_FULL384', 384)]:
        for fold in [-1, 0, 1, 2, 3, 4]:
            reference = base / f'reference_D48/fold{fold}' if rank == 48 else base / f'libraries/{name}/fold{fold}'
            proof_path = (ROOT / f'stage3_ablations/end_to_end/libraries/E1_DIRECTION_MATCHED/fold{fold}/COMPLETE.json') if rank == 48 else reference / 'COMPLETE.json'
            proof = read(proof_path)
            payload = pickle.loads(Path(proof['artifact']['path']).read_bytes())
            artifact = reference / 'FIT_GENERALIZATION.npz'
            saved = np.load(artifact)
            assert payload['basis'].shape == (384, rank)
            if rank == 384:
                assert np.array_equal(payload['basis'], np.eye(384))
            sources.extend([ref(proof_path), ref(artifact)])
            for split, key in [('fit', 'fit_indices'), ('held_session', 'held_indices')]:
                ids = np.asarray(payload[key])
                if not len(ids):
                    continue
                assert np.array_equal(ids, saved[split + '_indices'])
                if split == 'fit':
                    owner = np.asarray(payload['cluster']['labels'])
                else:
                    delta = arrays['teacher'][ids] - arrays['base'][ids]
                    unit = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
                    owner = np.argmax(unit @ payload['cluster']['centers'].T, axis=1)
                for method in ['centroid_D0', 'mlp']:
                    failure = saved[split + '_' + method + '_failure_RMS']
                    success = saved[split + '_' + method + '_success_RMS']
                    assert len(failure) == len(success) == len(ids)
                    assert np.isfinite(failure).all() and np.isfinite(success).all()
                    for cluster in range(8):
                        take = np.flatnonzero(owner == cluster)
                        if not len(take):
                            continue
                        rows.append(dict(space=name, rank=rank, fold=fold,
                                         split=split, method=method, cluster=cluster,
                                         pairs=len(take), sessions=len({pack['rows'][int(i)]['session'] for i in ids[take]}),
                                         failure_RMS=float(failure[take].mean()),
                                         optimized_success_fixed_point_RMS=float(success[take].mean())))
                    subtotal = [r for r in rows if r['space'] == name and r['fold'] == fold and r['split'] == split and r['method'] == method]
                    assert sum(r['pairs'] for r in subtotal) == len(ids)
                    assert abs(sum(r['pairs'] * r['failure_RMS'] for r in subtotal) / len(ids) - float(failure.mean())) < 1e-12
                    assert abs(sum(r['pairs'] * r['optimized_success_fixed_point_RMS'] for r in subtotal) / len(ids) - float(success.mean())) < 1e-12
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'PER_CLUSTER_PHYSICAL_RMS.csv'
    with target.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic(output / 'COMPLETE.json', dict(
        status='PASS_B13_SPACE_PER_CLUSTER_FIT_AND_HELD_DIAGNOSTIC_AUDIT',
        time=stamp(), input_pairs=len(pack['rows']), rows=rows,
        source_files=sources, per_cluster_csv=ref(target),
        physical_dimension=384, raw_operator_before_alpha_and_clipping=True,
        no_new_training_or_inference=True,
        held_cluster_owner_uses_privileged_paired_direction=True,
        optimized_success_not_natural_high_quality_preservation=True,
        no_behavior_or_PDMS_conclusion_from_this_audit=True,
    ), True)
    print('PER_CLUSTER_SPACE_GENERALIZATION_AUDIT_PASS', len(rows), flush=True)


if __name__ == '__main__':
    main()
