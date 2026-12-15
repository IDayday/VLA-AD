"""Frozen-model native G5 terminal trajectories: indices, noise axes and shard merge."""
from b22_common_v1 import *
import argparse


def audit(group):
    import numpy as np
    selection = ROOT/'selection'/group/'FINAL_SELECTION_V1.json'
    budget = ROOT/'selection'/group/'BUDGET_REPRESENTATIVE_V1.json'
    if not selection.exists() and not budget.exists():
        return
    allowed_weights = set()
    freezes = []
    for path,keys in [(selection,['budget_selected','budget_best_updated','sufficient_selected','sufficient_best_updated']),
                      (budget,['selected','best_updated'])]:
        if path.exists():
            d = read(path)
            assert not d.get('TEST_used',d.get('TEST_used_for_selection',True))
            freezes.append(ref(path))
            allowed_weights.update(d[k]['weights']['sha256'] for k in keys if d[k].get('weights'))
    meta = read(ROOT/'manifests/DATA_V2.json')
    for source in sorted((ROOT/'evaluation'/group).glob('FINAL_*/COMPLETE.json')):
        out = ROOT/'acceptance'/group/'terminal_predictions'/(source.parent.name+'.json')
        if out.exists():
            continue
        d = read(source)
        assert d['status'] == 'COMPLETE_B22_NATIVE_POLICY_PREDICTIONS' and d['weights']['sha256'] in allowed_weights
        spec = read(d['spec']['path'])
        assert spec['weights'] == d['weights'] and spec['frozen_selection'] in freezes
        assert spec['no_TEST_control_of_model_selection']
        ids = meta['indices'][spec['population']]
        assert spec['indices'] == ids and d['scenes'] == len(ids)
        assert d['noises'] == 5 and d['actual_devices'] == 16 and d['world'] == 64
        assert sha(d['artifact']['path']) == d['artifact']['sha256']
        merged = np.load(d['artifact']['path'])
        assert np.array_equal(merged['indices'],np.asarray(ids))
        values = merged['trajectories']
        assert values.shape == (len(ids),5,8,3) and np.isfinite(values).all()
        lookup = {i:j for j,i in enumerate(ids)}
        seen = set()
        devices = set()
        for rank,path in enumerate(d['rank_receipts']):
            r = read(path)
            assert r['world'] == 64 and r['rank'] == rank and r['weights'] == d['weights']
            assert r['no_reference_or_training_rollout_sampler']
            assert r['final_sampler'] == 'original G5 scalar, FP32, 20261008 per-token S0-S4'
            assert r['cache_scope'] == ('TEST_v2' if spec['population'] == 'TEST' else 'formal')
            expected = ids[rank::64]
            shard = np.load(r['artifact']['path'])
            assert np.array_equal(shard['indices'],np.asarray(expected))
            assert np.array_equal(shard['trajectories'],values[[lookup[i] for i in expected]])
            assert seen.isdisjoint(expected)
            seen.update(expected)
            devices.add(r['physical_device'])
        assert seen == set(ids) and len(devices) == 16
        save(out,dict(status='PASS_B22_TERMINAL_FROZEN_POLICY_FULL_TRAJECTORIES_AND_SHARD_MERGE',time=stamp(),
            group=group,population=spec['population'],source=ref(source),selection=spec['frozen_selection'],
            actual_devices=16,logical_workers=64,scenes=len(ids),noises=5,
            exact_population_indices=True,all_trajectory_elements_finite=True,
            full_shard_to_final_merge_exact=True,original_native_G5_noise_protocol=True,
            coordinate_minimum=values.min(axis=(0,1,2)).tolist(),coordinate_maximum=values.max(axis=(0,1,2)).tolist(),
            no_scientific_selection_or_training_changed=True,official_scores_still_separate=True))
        print('TERMINAL_PREDICTION_INDEPENDENT_AUDIT_PASS',group,spec['population'],len(ids),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group',required=True,choices=GROUPS)
    audit(parser.parse_args().group)
