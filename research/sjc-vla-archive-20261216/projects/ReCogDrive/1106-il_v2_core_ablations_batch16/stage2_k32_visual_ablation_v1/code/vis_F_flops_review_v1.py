"""Offline coverage review and declared-shape extrapolation of the short probe.

No production forward, model update, checkpoint or timing is performed here.
"""
from vis_common_v1 import *
import math


def review(counter):
    assert not counter['formula_errors']
    unknown = counter['uncovered_operators']
    assert not unknown or unknown == {'aten.sign': 1}, unknown
    if unknown:
        shape = counter['shapes']['aten.sign']
        assert shape['inputs'][0]['shape'] == [4, 528]
        assert not shape['inputs'][0]['requires_grad']
    return dict(matrix=counter['registered_kernel_FLOPs'],
        scalar_estimate=counter['estimated_scalar_FLOPs'],
        excluded_sign_elements=2112 if unknown else 0,
        sign_is_pair_label_comparison_not_floating_arithmetic=True,
        unresolved_arithmetic_operators=[],
        counted=counter['covered_FLOPs_including_estimates'])


def main():
    path = ROOT / 'engineering/F_SHORT_FLOPS_V1.json'
    data = read(path)
    assert data['status'] == 'COLLECTED_VISUAL_F_LOGICAL_FLOPS_REQUIRES_COVERAGE_REVIEW'
    assert data['formal_world'] == 16 and data['formal_updates'] == 5364
    assert data['global_executed_scenes_per_step'] == 64
    position = review(data['frozen_position_forward'])
    # The production setup pre-encodes the full 115434-scene candidate cache
    # on every rank, including outside-TRAIN rows; only TRAIN enters the loss.
    setup_factor = data['formal_position_setup_scenes_per_rank'] * 16 / 4
    rows = []
    for row in data['rows']:
        assert row['local_scenes'] == 4 and row['candidates'] == 33
        mode = row['mode']
        scientific = read(ROOT / 'acceptance' / (mode + '_MODEL_V1.json'))
        course = scientific['full_course']
        assert course['updates'] == 5364 and course['world'] == 16
        assert scientific['chosen_epoch'] == 4
        assert row['nominal_trainable_parameters'] == course['nominal_trainable_parameters']
        phases = {name: review(value) for name, value in row['phases'].items()}
        factor = 16 * course['updates']
        matrix = sum(v['matrix'] for v in phases.values()) * factor
        scalar = sum(v['scalar_estimate'] for v in phases.values()) * factor
        setup_matrix = position['matrix'] * setup_factor
        setup_scalar = position['scalar_estimate'] * setup_factor
        total = matrix + scalar + setup_matrix + setup_scalar
        assert math.isfinite(total) and total > 0
        rows.append(dict(mode=mode, phases=phases,
            per_rank_step_scenes=4, world=16, optimizer_updates=course['updates'],
            executed_training_exposures=course['executed_exposures'],
            valid_training_exposures=course['valid_exposures'],
            loop_matrix_FLOPs=matrix, loop_scalar_estimated_FLOPs=scalar,
            frozen_position_setup_matrix_FLOPs=setup_matrix,
            frozen_position_setup_scalar_estimated_FLOPs=setup_scalar,
            F_course_model_algorithmic_FLOPs=total,
            F_course_model_algorithmic_PFLOPs=total/1e15,
            prefix_same_as_full_course_because_selected_epoch4=True,
            scientific_acceptance=ref(ROOT / 'acceptance' / (mode + '_MODEL_V1.json'))))
    save(ROOT / 'costs/F_LOGICAL_FLOPS_REVIEW_V1.json', dict(
        status='PASS_DECLARED_SHORT_PROBE_ARITHMETIC_COVERAGE_AND_SHAPE_EXTRAPOLATION',
        time=stamp(), rows=rows, source=ref(path), frozen_position_per_four_scenes=position,
        MAC_FLOPs=2, production_weights_outputs_and_timing_unchanged=True,
        no_hardware_instruction_count_or_end_to_end_compute_claim=True,
        limitations=['Scalar and transcendental work uses declared algebraic estimates.',
            'Small fused bias and mask operations are approximate, not instruction exact.',
            'Communication, I/O, random sampling and full-TRAIN gap-scale preprocessing excluded.',
            'Original G, A, visual pretraining, existing feedback and deployment are separate.',
            'Two engineering-copy updates on DSW are not additional scientific training.']))
    print('VISUAL_F_LOGICAL_FLOPS_REVIEW_PASS',
        {r['mode']: r['F_course_model_algorithmic_PFLOPs'] for r in rows}, flush=True)


if __name__ == '__main__':
    main()
