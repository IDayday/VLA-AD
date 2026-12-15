"""Read actual feedback independently; formal native core is the sole comparator."""
from b13_common import *


def main():
    import numpy as np
    base = ROOT / 'stage3d_native_core_space_v1'
    out = base / 'ALL_FIVE_LIBRARY_FULL_ORACLE_AUDIT.json'
    assert not out.exists()
    meta = read(NV / 'resources/DATA.json')
    official = read(ROOT / 'stage2_strength/MAIN_METHOD_SELECTION.json')
    source = ROOT / 'stage2_strength/L15/merged/COMPLETE.json'
    core = np.load(read(source)['components']['path'], mmap_mode='r')
    names = ['NATIVE_D64', 'NATIVE_FULL384'] + [
        f'INDEPENDENT_RANDOM384_S{s}' for s in [2026111401, 2026111402, 2026111403]
    ]
    assert core.shape[:3] == (115434, 9, 5)
    rows = []
    for name in names:
        path = base / f'feedback/{name}/merged/COMPLETE.json'
        feedback = read(path)
        actual = np.load(feedback['components_path'], mmap_mode='r')
        assert actual.shape == core.shape
        for pop in ['TRAIN', 'TUNE', 'TEST']:
            indices = np.asarray(meta['indices'][pop])
            values = np.asarray(actual[indices])
            original = np.asarray(core[indices])
            assert np.isfinite(values).all()
            base_error = float(abs(values[:, 0] - original[:, 0]).max())
            assert base_error < 1e-10
            # One scene-fixed candidate is selected after its five-noise mean.
            means = values[..., 0].mean(axis=2) * 100
            reference = original[..., 0].mean(axis=2) * 100
            oracle = means.max(axis=1)
            base_scores = means[:, 0]
            assert np.all(oracle >= base_scores - 1e-10)
            rows.append(dict(
                library=name, population=pop, scenes=len(indices),
                Oracle=float(oracle.mean()),
                Base=float(base_scores.mean()),
                formal_core_Oracle=float(reference.max(axis=1).mean()),
                delta_formal_core_Oracle=float((oracle-reference.max(axis=1)).mean()),
                exact_Base_max_error=base_error, source=ref(path),
            ))
    atomic(out, dict(
        status='PASS_B13_ALL_FIVE_CORRECTED_NATIVE_LIBRARY_ORACLES', time=stamp(),
        sole_primary_reference=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'),
        ordinary_core_TEST_three_training_seed_mean=92.40739184664649,
        formal_core_feedback=ref(source), rows=rows,
        all_115434_scenes_and_five_noises=True,
        avg_noise_then_max_candidate=True,
        not_ordinary_model_performance=True,
        E1_never_substituted_for_core=True,
    ), True)
    for row in rows:
        if row['population'] == 'TEST': print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
