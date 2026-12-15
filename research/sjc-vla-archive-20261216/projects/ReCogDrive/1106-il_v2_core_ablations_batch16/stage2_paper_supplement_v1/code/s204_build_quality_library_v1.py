"""Same centroid construction, replace only the training pair quality rule."""
from pathlib import Path
import copy
import numpy as np
import build_static_libraries_v1 as libraries
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]


def main():
    original_sources = libraries.sources
    pair_path = ROOT / 'S204_quality_pairs_gpu_v2/PAIRS.json'
    pair = read(pair_path)
    assert pair['real_quality_arm_request_and_cap_identity_all_2386']
    assert pair['GPU_replay_max_mean_delta_error_against_16_saved_GPU_edits'] < 2e-6
    def own_sources():
        baseline, _, _, fitted = original_sources()
        baseline = copy.deepcopy(baseline)
        baseline['pairs'] = ref(pair_path)
        return baseline, pair, np.load(pair['artifact']['path']), fitted
    libraries.sources = own_sources
    path = libraries.make(dict(name='S204_GT_QUALITY_K32', kind='S204_GT_QUALITY',
                               K=32, pair_indices=list(range(2386)), fraction=1.))
    save(ROOT / 'resources/S204_GT_LIBRARY_V1.json', dict(
        status='READY_B16_S204_GT_ERROR_CRITERION_LIBRARY', library=ref(path),
        quality_selection=ref(ROOT / 'analysis/S204_endpoint_selection/COMPLETE.json'),
        effective_pairs=ref(pair_path), same_fixed_centroid_recipe=True,
        original_real_quality_arm_reused_after_exact_request_and_cap_check=True,
        no_actual_ePDMS_prefilter_of_GT_selected_pairs=True,
        physical_scalar_amplitude_control_from_original_main=True,
        G_feedback_and_A_F_training_still_required=True))
    print('S204_GT_QUALITY_LIBRARY_READY', path, flush=True)


if __name__ == '__main__':
    main()
