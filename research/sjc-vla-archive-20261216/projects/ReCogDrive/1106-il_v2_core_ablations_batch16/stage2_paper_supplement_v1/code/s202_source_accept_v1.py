"""Base sampling coverage and per-execution joint Oracle; no selector labels leaked."""
from pathlib import Path
import sys
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path.insert(0, str(B16 / 'frozen/train_v1'))
from b13_v2_policy_math import oracle, compose


def main():
    folder = B16 / 'feedback/S2/S202_BASE33/K32'
    source = folder / 'merged/v1/L0/COMPLETE.json'
    d = read(source); arrays = d['arrays']
    assert d['K'] == 32 and d['scenes'] == 115434 and d['dose'] == 1
    markers = [read(folder / f'formal/workers/rank{i:03d}/COMPLETE.json') for i in range(1024)]
    assert sum(row['scenes'] for row in markers) == 115434
    assert len({row['physical_device'] for row in markers}) == 16
    delta = np.load(arrays['delta'], mmap_mode='r')
    plans = np.load(arrays['trajectories'], mmap_mode='r')
    terms = np.load(arrays['terms'], mmap_mode='r')
    edge = np.load(arrays['edge'], mmap_mode='r')
    previous = np.load(d['previous'])
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    old = np.load(read(baseline['feedback']['path'])['arrays']['trajectories'], mmap_mode='r')
    for i in range(0, len(delta), 512):
        assert not np.any(delta[i:i+512])
        assert np.array_equal(plans[i:i+512, 0], old[i:i+512, 0])
    assert np.isfinite(plans).all()
    meta = read(B16.parent / '1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    rows = []
    for population in ['TRAIN', 'TUNE', 'TEST']:
        ids = np.asarray(meta['indices'][population])
        lookup = {int(index): i for i, index in enumerate(ids)}
        prev = np.asarray([lookup.get(int(previous[index]), -1) for index in ids])
        T, E = np.asarray(terms[ids]), np.asarray(edge[ids])
        choice = np.zeros((len(ids), 5), np.int64)
        values = np.zeros((len(ids), 5))
        for noise in range(5):
            pick, score = oracle(T[:, :, noise:noise+1], E[:, noise:noise+1], prev)
            choice[:, noise] = pick; values[:, noise] = score[:, 0]
            actual = compose(T[:, :, noise:noise+1], E[:, noise:noise+1], prev, pick)
            assert np.max(abs(actual[:, 0] - values[:, noise])) < 1e-10
        zero = compose(T, E, prev, np.zeros(len(ids), np.int64))
        output = ROOT / 'cache/S202_primary_Oracle' / population
        output.mkdir(parents=True, exist_ok=False)
        artifact = output / 'PER_EXECUTION_ORACLE.npz'
        np.savez(artifact, indices=ids, choice=choice, values=values, Base=zero)
        rows.append(dict(population=population, scenes=len(ids), Base_ePDMS=float(zero.mean()),
                         per_execution_Oracle=float(values.mean()),
                         per_noise_Oracle=values.mean(0).tolist(),
                         fixed_index_Oracle_diagnostic=next(row['Oracle_ePDMS'] for row in d['rows'] if row['population']==population),
                         result=ref(artifact), ordinary=False,
                         selection_constraint='Independent current-candidate choice per evaluation noise, with joint adjacent-frame EC within that noise.'))
    duplicates = np.zeros((115434, 5), np.int16)
    for i in range(115434):
        for noise in range(5):
            x = np.ascontiguousarray(plans[i, :, noise]).reshape(33, -1)
            duplicates[i, noise] = 33 - len(np.unique(x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1])))))
    path = ROOT / 'cache/S202_BITWISE_DUPLICATE_COUNTS.npy'
    np.save(path, duplicates)
    save(ROOT / 'resources/S202_SOURCE_ACCEPTANCE_V1.json', dict(
        status='PASS_B16_S202_FULL_BASE_SAMPLING_NATIVE_FEEDBACK', full_feedback=ref(source),
        library=ref(ROOT / 'libraries/S202_BASE33/COMPLETE.json'),
        all_115434_scenes_all_33_candidates_five_noises=True,
        candidate0_native_Base_trajectories_byte_exact=True, all_edits_strict_zero=True,
        primary_Oracle_rows=rows, fixed_index_Oracle_is_diagnostic_only=True,
        bitwise_duplicate_counts=ref(path),
        scene_noise_pairs_with_duplicates=int((duplicates>0).sum()),
        total_duplicate_trajectories=int(duplicates.sum()),
        duplicate_definition='Bitwise identical 8x3 float32 trajectories within a scene/noise; near-duplicates not counted.',
        no_candidates_deleted_or_resampled=True, actual_F_training_still_required=True))
    print('S202_BASE_FEEDBACK_FULLY_ACCEPTED', rows, flush=True)


if __name__ == '__main__':
    main()
