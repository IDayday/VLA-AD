"""Separate missing-space energy from in-space prediction error, without training."""
from b13_common import *
import pickle
import numpy as np


def main():
    base = ROOT / 'stage3c_space_end_to_end'
    output = base / 'projection_error_decomposition_v1'
    assert not (output / 'COMPLETE.json').exists()
    pack = read(base / 'PAIRS.json')
    arrays = np.load(pack['artifact']['path'])
    rows, sources = [], []
    for name, rank in [('D48', 48), ('SPACE_D64', 64), ('SPACE_FULL384', 384)]:
        for fold in [-1, 0, 1, 2, 3, 4]:
            folder = base / f'reference_D48/fold{fold}' if rank == 48 else base / f'libraries/{name}/fold{fold}'
            path = ROOT / f'stage3_ablations/end_to_end/libraries/E1_DIRECTION_MATCHED/fold{fold}/COMPLETE.json' if rank == 48 else folder / 'COMPLETE.json'
            payload = pickle.loads(Path(read(path)['artifact']['path']).read_bytes())
            saved_path = folder / 'FIT_GENERALIZATION.npz'
            saved = np.load(saved_path)
            B = np.asarray(payload['basis'], dtype=np.float64)
            assert np.max(abs(B.T @ B - np.eye(rank))) < 1e-8
            sources += [ref(path), ref(saved_path)]
            for split, key in [('fit', 'fit_indices'), ('held_session', 'held_indices')]:
                ids = payload[key]
                if not len(ids):
                    continue
                assert np.array_equal(saved[split + '_indices'], ids)
                delta = arrays['teacher'][ids] - arrays['base'][ids]
                perpendicular = delta - (delta @ B) @ B.T
                floor_squared = np.square(perpendicular).mean(1)
                for method in ['centroid_D0', 'mlp']:
                    total = saved[split + '_' + method + '_failure_RMS']
                    parallel_squared = total ** 2 - floor_squared
                    assert float(parallel_squared.min()) > -1e-8
                    parallel_squared = np.maximum(parallel_squared, 0)
                    assert np.max(abs(total ** 2 - parallel_squared - floor_squared)) < 1e-8
                    rows.append(dict(space=name, rank=rank, fold=fold, split=split,
                                     method=method, pairs=len(ids),
                                     total_RMS=float(total.mean()),
                                     perpendicular_floor_RMS=float(np.sqrt(floor_squared).mean()),
                                     parallel_error_RMS=float(np.sqrt(parallel_squared).mean()),
                                     total_mean_square=float(np.square(total).mean()),
                                     perpendicular_mean_square=float(floor_squared.mean()),
                                     parallel_error_mean_square=float(parallel_squared.mean())))
    summary = []
    for name in ['D48', 'SPACE_D64', 'SPACE_FULL384']:
        for split in ['fit', 'held_session']:
            take = [r for r in rows if r['space'] == name and r['split'] == split and r['method'] == 'mlp' and (r['fold'] == -1 if split == 'fit' else r['fold'] >= 0)]
            n = sum(r['pairs'] for r in take)
            assert n == len(pack['rows'])
            summary.append(dict(space=name, split=split, pairs=n, **{
                key: sum(r[key] * r['pairs'] for r in take) / n
                for key in ['total_RMS', 'perpendicular_floor_RMS', 'parallel_error_RMS',
                            'total_mean_square', 'perpendicular_mean_square', 'parallel_error_mean_square']}))
    atomic(output / 'COMPLETE.json', dict(
        status='PASS_B13_SPACE_ORTHOGONAL_ERROR_DECOMPOSITION', time=stamp(),
        rows=rows, summary=summary, source_files=sources,
        physical_dimension=384,
        identity='total_squared_RMS = perpendicular_squared_RMS + parallel_squared_RMS',
        equality_holds_for_each_pair_not_sum_of_mean_RMS=True,
        unnormalized_raw_operator_before_alpha_clipping=True,
        not_actual_PDMS_or_proof_of_causal_overfitting=True,
        no_new_training_or_inference=True,
    ), True)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
