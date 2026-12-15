"""Independently recompute accepted model aggregates from small raw arrays."""
from b19_common import *
import argparse
import math
import numpy as np


def one(branch):
    root = branch_root(branch)
    accepted = root / 'acceptance/FULL_RESULTS_V1.json'
    d = read(accepted)
    assert d['status'] == 'PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE'
    output = root / 'acceptance/INDEPENDENT_RAW_COMPLETENESS_CHECK_V2.json'
    if output.exists():
        assert read(output)['accepted_model'] == ref(accepted)
        return
    meta = read(NV / 'resources/DATA.json')
    counts = {'TRAIN': 85813, 'TUNE': 17475, 'TEST': 12146}
    assert {r['population']: r['scenes'] for r in d['rows']} == counts
    checked = []
    for row in d['rows']:
        path = row['evidence']['path']
        assert ref(path) == row['evidence']
        e = read(path)
        assert ref(e['result']['path']) == e['result']
        with np.load(e['result']['path']) as a:
            assert np.array_equal(a['indices'], np.asarray(meta['indices'][row['population']]))
            selected, base = a['selected_per_noise'], a['Base_per_noise']
            assert selected.shape == base.shape == (counts[row['population']], 5)
            assert np.isfinite(selected).all() and np.isfinite(base).all()
            assert a['scores'].shape == (counts[row['population']], 33)
            assert np.array_equal(a['choice'], a['scores'].argmax(1))
            assert np.array_equal(np.bincount(a['choice'], minlength=33), row['choice_counts'])
            assert math.isclose(float(selected.mean()), row['ordinary_ePDMS'], abs_tol=1e-9)
            assert math.isclose(float(base.mean()), row['Base_ePDMS'], abs_tol=1e-9)
            assert np.allclose(selected.mean(0), row['per_noise'], atol=1e-9, rtol=0)
        assert math.isclose(sum(g['whole_population_contribution'] for g in row['groups']), row['gain'], abs_tol=1e-9)
        checked.append(dict(population=row['population'], scenes=row['scenes'],
                            ordinary_ePDMS=row['ordinary_ePDMS'], evidence=row['evidence'], raw_arrays=e['result']))
    cfg = read(d['config']['path'])
    folder = Path(cfg['workflow_root']) / 'scorers' / cfg['name'] / 'formal'
    curve = []
    for epoch in range(5):
        path = folder / f'epoch{epoch}/evaluation/TUNE/COMPLETE.json'
        value = read(path)
        assert value['scenes'] == 17475
        curve.append(dict(epoch=epoch, ePDMS=value['ePDMS'], evidence=ref(path)))
    chosen = d['TUNE_selected_epoch']
    assert math.isclose(curve[chosen]['ePDMS'], max(r['ePDMS'] for r in curve), abs_tol=1e-9)
    save(output, dict(status='PASS_INDEPENDENT_RAW_FULL_POPULATION_AND_TUNE_SELECTION_RECHECK',
        time=stamp(), branch=branch, accepted_model=ref(accepted), checked=checked, full_TUNE_curve=curve,
        selected_epoch=chosen, no_training_or_model_selection_changes=True,
        no_large_weight_or_trajectory_cache_rehash_for_this_small_array_check=True))
    print('B19_INDEPENDENT_RAW_FULL_RESULT_RECHECK_PASS', branch, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', choices=BRANCHES)
    args = parser.parse_args()
    for branch in [args.branch] if args.branch else BRANCHES:
        if (branch_root(branch) / 'acceptance/FULL_RESULTS_V1.json').exists():
            one(branch)
