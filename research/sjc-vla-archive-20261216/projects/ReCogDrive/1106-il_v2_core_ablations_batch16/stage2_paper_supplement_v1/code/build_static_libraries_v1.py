"""Three independent random spaces and the predeclared 3x3 data-capacity grid."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import multiprocessing
import pickle
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path.insert(0, str(B16 / 'frozen/train_v1'))
from s201_actual_matching_v1 import read, ref, save


def sources():
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    pair = read(baseline['pairs']['path'])
    pack = np.load(pair['artifact']['path'])
    fitted = pickle.loads(Path(read(baseline['fit']['path'])['artifact']['path']).read_bytes())
    return baseline, pair, pack, fitted


def prepare_sampling():
    baseline, pair, _, _ = sources()
    assert pair['pairs'] == baseline['pairs_count'] == 2386
    sessions = np.asarray([row['session'] for row in pair['rows']])
    rng = np.random.default_rng(2026110870)
    priorities = []
    for session in sorted(set(sessions)):
        ids = np.flatnonzero(sessions == session)
        ids = ids[rng.permutation(len(ids))]
        for rank, index in enumerate(ids):
            # Cover every session once, then approximate proportional allocation.
            priority = -1. + rng.random() * 1e-6 if rank == 0 else rank / len(ids)
            priorities.append((priority, rng.random(), int(index)))
    order = np.asarray([row[2] for row in sorted(priorities)], np.int64)
    assert len(np.unique(order)) == 2386
    folder = ROOT / 'resources/S207_sampling'
    folder.mkdir(parents=True, exist_ok=False)
    artifact = folder / 'NESTED_ORDER.npy'
    np.save(artifact, order)
    subsets = []
    for fraction, count in [(.25, 597), (.5, 1193), (.75, 1790)]:
        ids = np.sort(order[:count])
        assert len(set(sessions[ids])) == len(set(sessions))
        subsets.append(dict(fraction=fraction, count=count, pair_indices=ids.tolist(),
                            tokens=[pair['rows'][i]['token'] for i in ids],
                            sessions=len(set(sessions[ids]))))
    save(folder / 'COMPLETE.json', dict(
        status='FROZEN_B16_S207_NESTED_TRAIN_ONLY_SUBSETS', seed=2026110870,
        source_pairs=baseline['pairs'], order=ref(artifact), subsets=subsets,
        rule='One shuffled example per source TRAIN session first, then within-session normalized rank; nested prefixes; ceil sizes.',
        no_TUNE_or_TEST_read=True, no_cluster_or_score_based_sampling=True,
        only_constructing_experts_not_A_or_F_population_reduction=True))
    return subsets


def make(spec):
    import b13_common
    b13_common.TASKROOT = ROOT
    b13_common.environment('static_library/' + spec['name'], 'v2')
    import torch
    from threadpoolctl import threadpool_limits
    from b13_expert_fit import modules
    from scipy.optimize import linear_sum_assignment
    torch.set_num_threads(1)
    baseline, pair, pack, fitted = sources()
    f = pack['base'].astype(np.float64)
    s = pack['teacher'].astype(np.float64)
    indices = np.asarray(spec['pair_indices'], np.int64)
    f, s = f[indices], s[indices]
    d = s - f
    rms = np.sqrt(np.square(d).mean(1))
    geo, _ = modules(); geo.K_MENU = tuple(range(1, 33))
    sessions = [pair['rows'][i]['session'] for i in indices]
    tokens = [pair['rows'][i]['token'] for i in indices]
    with threadpool_limits(limits=1):
        if spec['kind'] == 'S205_RANDOM_SPACE':
            rng = np.random.default_rng(spec['construction_seed'])
            gaussian = rng.standard_normal((384, 48))
            basis, upper = np.linalg.qr(gaussian, mode='reduced')
            signs = np.where(np.diag(upper) < 0, -1., 1.)
            basis *= signs[None]
            labels = fitted['cluster']['labels'].copy()
            canonical = read(baseline['selection']['path'])['permutations']['-1']
            clustering = None
            assert len(indices) == 2386
        else:
            space = geo.fit_space(f, s, rms, 'D', 'valid_shared384', 48)
            assert space['status'] == 'VALID_SPACE'
            basis = space['basis']
            geometry = geo.geometry(basis, dict(view='valid_shared384'),
                                    np.full(len(indices), .5), d, rms)
            identity = hashlib.sha256((pair['artifact']['sha256'] + '|' +
                                       hashlib.sha256(indices.tobytes()).hexdigest() + '|-1').encode()).hexdigest()
            clustering = geo.cluster(geometry, 'C_to_P', spec['K'], tokens, sessions, identity)
            assert clustering['status'] == 'VALID_DIRECTION_CLUSTER'
            labels = clustering['labels']
            anchors = np.random.default_rng(2026111326 + spec['K']).normal(size=(spec['K'], 384))
            anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
            row, column = linear_sum_assignment(-(anchors @ clustering['centers'].T))
            assert np.array_equal(row, np.arange(spec['K']))
            canonical = column.tolist()
        assert np.max(abs(basis.T @ basis - np.eye(48))) < 1e-10
        values, groups = [np.zeros(384)], []
        projected = d @ basis
        for cluster in canonical:
            ix = np.flatnonzero(labels == cluster)
            assert len(ix), ('empty original fitting group', spec['name'], cluster)
            units = projected[ix] / np.maximum(np.linalg.norm(projected[ix], axis=1, keepdims=True), 1e-12)
            mean = units.mean(0); length = np.linalg.norm(mean)
            assert length > 1e-12
            q = mean / length * baseline['D0'] * np.sqrt(384.)
            physical = (2 * q) @ basis.T
            physical *= min(1., 2 * baseline['D0'] / np.sqrt(np.square(physical).mean()))
            values.append(physical)
            groups.append(dict(original_cluster=int(cluster), pairs=len(ix),
                               original_pair_members=indices[ix].tolist(),
                               sessions=sorted(set(sessions[j] for j in ix)),
                               angular_dispersion=float(1 - length)))
    values = np.asarray(values, np.float32)
    assert values.shape == (spec['K'] + 1, 384) and np.isfinite(values).all() and not values[0].any()
    actual_rms = np.sqrt(np.square(values[1:].astype(float)).mean(1))
    assert np.max(abs(actual_rms - 2 * baseline['D0'])) < 1e-7
    folder = ROOT / 'libraries' / spec['name']
    folder.mkdir(parents=True, exist_ok=False)
    artifact = folder / 'LIBRARY.npz'
    np.savez(artifact, delta=values, basis=basis, labels=labels,
             canonical=np.asarray(canonical), pair_indices=indices,
             teacher_permutation=np.arange(len(indices)))
    proof = dict(status='FROZEN_B16_FIXED_CENTRE_LIBRARY', branch='S2', variant=spec['name'],
                 kind=spec['kind'], K=spec['K'], dimension=48,
                 construction_seed=spec.get('construction_seed', 0), training_seed=20261027,
                 dose=1., D0=baseline['D0'], native_alpha=2., native_cap_D0=2.,
                 artifact=ref(artifact), physical_RMS=actual_rms.tolist(), groups=groups,
                 source_baseline=ref(B16 / 'resources/NEW_BASELINE.json'), pairs=baseline['pairs'],
                 source_pair_indices=indices.tolist(), source_pair_count=len(indices),
                 operator_family='fixed centroid_D0', all_fitting_TRAIN_only=True,
                 no_TUNE_or_TEST_scores_used=True, original_full_data_scalar_RMS_control_retained=True,
                 feedback_storage=str(B16 / 'feedback/S2' / spec['name']))
    if spec['kind'] == 'S205_RANDOM_SPACE':
        proof.update(independent_Gaussian_QR_space=True,
                     learned_space_overlap_energy=float(np.square(basis.T @ fitted['basis']).sum() / 48),
                     no_random_seed_screening=True, original_cluster_members_and_canonical_unchanged=True)
    else:
        proof.update(fraction=spec['fraction'], basis_refitted_from_subset=True,
                     full384_direction_groups_refitted_from_subset=True,
                     same_subset_for_all_K=True)
    save(folder / 'COMPLETE.json', proof)
    print('STAGE2_STATIC_LIBRARY_READY', spec['name'], len(indices), flush=True)
    return str(folder / 'COMPLETE.json')


def main():
    subsets = prepare_sampling()
    jobs = [dict(name=f'S205_RANDOM48_C{seed}', kind='S205_RANDOM_SPACE', K=32,
                 construction_seed=seed, pair_indices=list(range(2386)))
            for seed in [2026110851, 2026110852, 2026110853]]
    jobs += [dict(name=f'S207_P{int(subset["fraction"] * 100)}_K{K}', kind='S207_DATA_CAPACITY',
                  K=K, pair_indices=subset['pair_indices'], fraction=subset['fraction'])
             for subset in subsets for K in [4, 8, 32]]
    with concurrent.futures.ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(make, spec) for spec in jobs]
        paths = [future.result() for future in futures]
    save(ROOT / 'resources/STATIC_LIBRARIES_V1.json', dict(
        status='READY_B16_S2_THREE_RANDOM_SPACES_AND_NINE_DATA_LIBRARIES',
        libraries=[ref(path) for path in paths], specification=ref(ROOT / 'resources/EXECUTION_SCOPE_V2.json'),
        full_data_scalar_amplitude_only_shared=True, not_A_or_F_training_data_reduction=True,
        no_driving_results_yet=True))
    print('STAGE2_STATIC_LIBRARIES_COMPLETE', len(paths), flush=True)


if __name__ == '__main__':
    main()
