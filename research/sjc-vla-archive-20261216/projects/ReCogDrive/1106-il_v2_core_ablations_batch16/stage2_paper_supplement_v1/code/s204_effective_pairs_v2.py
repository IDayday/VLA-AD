"""Replay original float32 GPU edit reductions on cached IL states; no G or VLM forward."""
from pathlib import Path
import json
import sys
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path.insert(0, str(B16 / 'frozen/train_v1'))


def main():
    import b13_common
    b13_common.TASKROOT = ROOT; b13_common.environment('S204_effective_pairs')
    import torch
    from b13_il_library import Inputs
    from r2_counterfactual import edited_value
    torch.set_num_threads(1)
    assert __import__('socket').gethostname().startswith('dsw-') and torch.cuda.device_count()==1
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    original = read(baseline['pairs']['path'])
    selection = read(ROOT / 'analysis/S204_endpoint_selection/COMPLETE.json')
    assert selection['selected_pairs'] == 2386 and selection['original_real_selection_recovers_same_2386_tokens']
    real = {row['token']: row for row in selection['all_case_real_winners']}
    # The real-quality arm must match original endpoint requests, not just token count.
    for case, provenance in zip(original['rows'], original['sources']):
        done = read(provenance['path']); old_cap = read(done['best']['path'])
        current = real[case['token']]; new_cap = read(current['source']['path'])
        request = np.load(new_cap['artifact']['path'])['parameters'][current['point']]
        expected = np.load(old_cap['selected_artifact']['path'])['request_delta']
        assert current['cap'] == old_cap['cap'] and np.array_equal(request, expected)
    inputs = Inputs(baseline['driver_conditions']['path'])
    class View:
        def mask(self, block, group): return self.valid, True
    errors = []
    for case, provenance in list(zip(original['rows'], original['sources']))[:16]:
        cap = read(read(provenance['path'])['best']['path'])
        archive = np.load(cap['selected_artifact']['path'])
        values = inputs.one(case['global_index']); view = View()
        view.prefix = {'interface_post': torch.tensor(values['z'],device='cuda')[None]}
        view.valid = torch.tensor(values['mask'],device='cuda').bool()
        _, statistics = edited_value(view, 'interface_post', 'valid_mean',
                                     torch.tensor(archive['request_delta'],device='cuda'), cap['cap'])
        error = float(abs(statistics['actual_delta_mean'].cpu().numpy() - archive['effective_delta']).max())
        assert error < 2e-6
        errors.append(error)
    archive = np.load(selection['selected_GT_requests']['path'])
    physical_manifest = read(read(B16 / 'resources/PHYSICAL_INPUTS.json')['cases']['path'])
    f, s, deltas, rows, relative = [], [], [], [], []
    for j, index in enumerate(archive['indices']):
        values = inputs.one(int(index)); view = View()
        view.prefix = {'interface_post': torch.tensor(values['z'],device='cuda')[None]}
        view.valid = torch.tensor(values['mask'],device='cuda').bool()
        _, statistics = edited_value(view, 'interface_post', 'valid_mean',
                                     torch.tensor(archive['requests'][j],device='cuda'), float(archive['cap'][j]))
        assert statistics['relative_edit'] <= archive['cap'][j] + 1e-7
        base = archive['base_mean'][j].astype(np.float64)
        delta = statistics['actual_delta_mean'].cpu().numpy().astype(np.float64)
        assert np.isfinite(delta).all() and np.linalg.norm(delta) > 0
        f.append(base); s.append(base + delta); deltas.append(delta)
        rows.append(physical_manifest['cases'][int(index)])
        relative.append(statistics['relative_edit'])
    folder = ROOT / 'S204_quality_pairs_gpu_v2'
    folder.mkdir(parents=True, exist_ok=False)
    artifact = folder / 'PAIRS.npz'
    np.savez(artifact, base=np.asarray(f), teacher=np.asarray(s), delta=np.asarray(deltas),
             indices=archive['indices'], GT_error=archive['GT_error'],
             baseline_GT_error=archive['baseline_GT_error'], relative_edit=np.asarray(relative))
    save(folder / 'PAIRS.json', dict(
        status='READY_B16_S204_GT_CRITERION_PAIRS', pairs=2386, rows=rows,
        artifact=ref(artifact), endpoint_pool_and_selection=ref(ROOT / 'analysis/S204_endpoint_selection/COMPLETE.json'),
        actual_edit_source=ref(Path(__import__('r2_counterfactual').__file__)),
        GPU_replay_max_mean_delta_error_against_16_saved_GPU_edits=max(errors),
        real_quality_arm_request_and_cap_identity_all_2386=True,
        real_quality_arm_frozen_library_can_be_reused=True,
        GT_rule_has_no_true_quality_admission_filter=True,
        original_FULLTRAIN_scalar_amplitude_control_retained=True,
        no_G_or_VLM_rerun=True, GPU_float32_native_edit_reduction_explicit=True,
        later_full_real_feedback_still_required=True))
    print('S204_GT_EFFECTIVE_PAIRS_READY', len(f), max(errors), flush=True)


if __name__ == '__main__':
    main()
