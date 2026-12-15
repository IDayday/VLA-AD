"""Independent array, training-course and cost acceptance for the two F arms."""
from vis_common_v1 import *
import argparse
import resource
import time


def paired(diff, sessions):
    import numpy as np
    unique, inverse = np.unique(sessions, return_inverse=True)
    sums = np.bincount(inverse, weights=diff)
    count = np.bincount(inverse)
    draw = np.random.default_rng(20261114).integers(0, len(unique), (5000, len(unique)))
    values = sums[draw].sum(1) / count[draw].sum(1)
    return dict(delta=float(diff.mean()), session_bootstrap_95pct=np.quantile(values, [.025, .975]).tolist(),
                sessions=len(unique), replicates=5000, training_seed_interval=False)


def main(mode):
    setup('accept_model_' + mode)
    import numpy as np
    import torch
    from b13_v2_policy_math import compose
    cfg = read(ROOT / 'configs' / (mode + '.json'))
    root = Path(cfg['workflow_root']); frozen = read(root / 'F_FROZEN.json')
    base = read(B16 / 'resources/NEW_BASELINE.json')
    sources = read(cfg['source_manifest']['path'])
    assert cfg['original_A_E4'] == base['auxiliary'] == sources['original_A_E4']
    assert cfg['K'] == 32 and cfg['dose'] == 1 and cfg['seed'] == 20261027
    for key in ['baseline', 'original_A_E4', 'baseline_F_initialization', 'native_F', 'feedback', 'metadata']:
        assert ref(sources[key]['path']) == sources[key], key
    assert sources['feedback'] == base['feedback']
    meta = read(sources['metadata']['path']); proof = read(sources['feedback']['path'])
    cost = read(root / 'F/formal/COST_AND_COURSE.json')
    init = read(root / 'F/formal/INITIALIZATION.json')
    assert cost['status'] == 'PASS_VISUAL_F_ACTUAL16_COURSE' and not cost['engineering_only']
    assert cost['world'] == 16 and len(set(cost['physical_devices'])) == 16
    assert cost['updates'] == 5364 and cost['valid_exposures'] == 343252 and cost['executed_exposures'] == 343296
    assert cost['all_rank_weights_equal'] and cost['no_A_G_or_expert_training']
    assert init['no_historical_learned_F_initialization'] and init['no_A_or_G_or_expert_training']
    assert init['source'] == cfg['source_manifest'] and init['world'] == 16
    assert cost['new_adapter_parameters'] == (814336 if mode == 'REUSE_RCD' else 0)
    assert cost['nominal_trainable_parameters'] == 5800966 + cost['new_adapter_parameters']
    all_rank_costs = [read(root / f'F/formal/rank{r:02d}_COST.json') for r in range(16)]
    for e in range(5):
        rows = [read(root / f'F/formal/epoch{e}/rank{r:02d}_FINAL.json') for r in range(16)]
        assert len({r['weights_sha256'] for r in rows}) == 1
        assert all(r['updated'] == 1341*e for r in rows)
        assert sum(r['valid_local_exposures'] for r in rows) == 85813*e
        assert read(root / f'F/formal/epoch{e}/COMPLETE.json')['all_rank_weights_equal']
    tunes = [read(root / f'evaluation/TUNE/epoch{e}/COMPLETE.json') for e in range(5)]
    assert frozen['epoch'] == max(tunes, key=lambda v: (v['ePDMS'], -v['epoch']))['epoch']
    assert not frozen['uses_TEST'] and frozen['F'] == ref(root / f'F/formal/epoch{frozen["epoch"]}/weights.pt')
    main_root = Path(base['scorer']['path']).parent / 'evaluation'
    previous = np.load(proof['previous'])
    population_rows = []
    cpu = time.process_time(); start = time.perf_counter()
    for population in ['TRAIN', 'TUNE', 'TEST']:
        epochs = range(5) if population == 'TUNE' else [frozen['epoch']]
        for e in epochs:
            path = root / f'evaluation/{population}/epoch{e}/COMPLETE.json'
            receipt = read(path); z = np.load(receipt['result']['path'])
            ix = np.asarray(meta['indices'][population], np.int64)
            assert np.array_equal(z['indices'], ix)
            scores, logits, choice = z['scores'], z['component_logits'], z['choice']
            assert scores.shape == (len(ix), 33) and logits.shape == (len(ix), 33, 6)
            assert np.isfinite(scores).all() and np.isfinite(logits).all()
            assert np.array_equal(choice, scores.argmax(1))
            lookup = {int(i): j for j, i in enumerate(ix)}
            prev = np.asarray([lookup.get(int(previous[i]), -1) for i in ix])
            terms = np.asarray(np.load(proof['arrays']['terms'], mmap_mode='r')[ix])
            edge = np.asarray(np.load(proof['arrays']['edge'], mmap_mode='r')[ix])
            actual = compose(terms, edge, prev, choice)
            zeros = compose(terms, edge, prev, np.zeros(len(ix), np.int64))
            assert np.array_equal(z['selected_per_noise'], actual)
            assert np.array_equal(z['Base_per_noise'], zeros)
            assert abs(float(actual.mean()) - receipt['ePDMS']) < 1e-10
            assert receipt['actual_joint_policy_EC'] and receipt['fixed_choice_S0_S4']
            assert actual.shape == (len(ix), 5) and np.isfinite(actual).all()
            if e != frozen['epoch']:
                continue
            main_proof = read(main_root / population / 'COMPLETE.json')
            main_result = np.load(main_proof['result']['path'])
            assert np.array_equal(main_result['indices'], ix)
            main_scores = main_result['selected_per_noise']
            sessions = np.asarray([meta['rows'][int(i)]['session'] for i in ix])
            delta = actual.mean(1) - zeros.mean(1)
            groups = []
            quality = zeros.mean(1)
            for label, mask in [('Base_lt70', quality < 70), ('Base_70_90', (quality >= 70) & (quality < 90)), ('Base_ge90', quality >= 90)]:
                if mask.any():
                    groups.append(dict(group=label, scenes=int(mask.sum()), Base=float(quality[mask].mean()),
                        selected=float(actual.mean(1)[mask].mean()), delta=float(delta[mask].mean()),
                        harmful_fraction=float((delta[mask] < -1e-8).mean()),
                        harmful_loss_sum=float(-delta[mask & (delta < -1e-8)].sum())))
            population_rows.append(dict(population=population, scenes=len(ix), epoch=e, ePDMS=float(actual.mean()),
                Base_ePDMS=float(zeros.mean()), core_ePDMS=float(main_scores.mean()),
                relative_to_Base=paired(delta, sessions), relative_to_core=paired(actual.mean(1)-main_scores.mean(1), sessions),
                per_noise=actual.mean(0).tolist(), intervention_fraction=float((choice != 0).mean()),
                choice_frequencies=np.bincount(choice, minlength=33).tolist(),
                choice_changed_vs_core_fraction=float((choice != main_result['choice']).mean()),
                groups=groups, source=ref(path), main_source=ref(main_root / population / 'COMPLETE.json')))
    # Distinguish nominal parameters, observed first-step gradients and actual
    # numerical updates. Zero gradients may still receive AdamW decay.
    first = torch.load(root / 'F/formal/epoch0/weights.pt', map_location='cpu', weights_only=False, mmap=True)
    last = torch.load(root / 'F/formal/epoch4/weights.pt', map_location='cpu', weights_only=False, mmap=True)
    activity = []
    for module in ['attention', 'heads', 'scene_adapter']:
        if first[module] is None:
            continue
        for key, value in first[module].items():
            other = last[module][key]
            activity.append(dict(name=module+'.'+key, elements=value.numel(),
                changed_elements=int((value != other).sum()), maximum_absolute_change=float((value-other).abs().max())))
    assert any(r['changed_elements'] for r in activity)
    gradient = read(root / 'F/formal/epoch1/rank00_EXPOSURE.json')
    selected_e = frozen['epoch']
    prefix_loop = sum(max(c['epoch_metrics'][e]['loop_wall_seconds'] for c in all_rank_costs) for e in range(selected_e))
    prefix = dict(selected_epoch=selected_e, updates=1341*selected_e, valid_exposures=85813*selected_e,
        executed_exposures=85824*selected_e, training_loop_wall_seconds=prefix_loop,
        allocated_GPU_hours_estimate_excluding_setup_checkpoints=16*prefix_loop/3600,
        not_independent_measured_allocation_or_complete_workflow_cost=True)
    save(ROOT / 'acceptance' / (mode + '_MODEL_V1.json'), dict(status='PASS_VISUAL_F_FULL_SCIENTIFIC_AND_COURSE_ACCEPTANCE',
        time=stamp(), mode=mode, rows=population_rows, chosen_epoch=selected_e,
        all_five_TUNE_epochs=[dict(epoch=t['epoch'], ePDMS=t['ePDMS']) for t in tunes],
        config=ref(ROOT / 'configs' / (mode + '.json')), source_manifest=cfg['source_manifest'], baseline=sources['baseline'],
        full_course=cost, selected_prefix=prefix, gradient_activity=gradient, weight_changes=activity,
        CPU_recorded_seconds_lower_bound=cost['CPU_seconds'], CPU_imports_and_child_setup_not_fully_measured=True,
        training_FLOPs=None, training_FLOPs_missing_reason='No validated scene-input-backward counter for this F graph; not borrowed from baseline',
        no_new_A_G_or_library_training=True, single_training_seed=True, Oracle_unchanged_by_identity=True,
        historical_core_selected_by_TEST=True, ablation_epoch_selected_by_full_TUNE=True,
        shared_asset_original_cost_not_zero=True, cache_preparation_allocation_and_raw_performance_still_separate=True,
        raw_performance_and_report_acceptance_still_required=True,
        acceptance_CPU_seconds=time.process_time()-cpu, acceptance_wall_seconds=time.perf_counter()-start,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('VISUAL_MODEL_SCIENTIFICALLY_ACCEPTED', mode, population_rows[-1]['ePDMS'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['NO_DINO', 'REUSE_RCD'], required=True)
    main(p.parse_args().mode)
