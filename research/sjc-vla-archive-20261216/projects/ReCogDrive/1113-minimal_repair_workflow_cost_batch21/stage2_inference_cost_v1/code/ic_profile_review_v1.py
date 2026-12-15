"""Independent arithmetic coverage review with an explicit interpolation bound."""
from ic_common_v2 import *
import math

def review_counts(counts):
    assert not counts['formula_errors']
    allowed={'aten.full','aten.masked_fill','aten.masked_fill_','aten.randn','aten.upsample_bicubic2d'}
    assert set(counts['uncovered_operators'])<=allowed,counts['uncovered_operators']
    upper=0
    if counts['uncovered_operators'].get('aten.upsample_bicubic2d'):
        shape=counts['shapes']['aten.upsample_bicubic2d']['outputs']['shape']
        # Five separable four-tap cubic interpolations with cubic coefficient
        # construction, coordinate/weight arithmetic included conservatively.
        # The present positional-grid operation is 32x32 ->32x32 (identity),
        # but no vendor-kernel copy shortcut is assumed without a trace.
        upper=256*math.prod(shape)*counts['uncovered_operators']['aten.upsample_bicubic2d']
    return dict(registered_matrix_FLOPs=counts['registered_kernel_FLOPs'],
        estimated_scalar_FLOPs=counts['estimated_scalar_FLOPs'],
        covered_model_algorithmic_FLOPs=counts['covered_FLOPs_including_estimates'],
        interpolation_unresolved_arithmetic_upper_bound=upper,
        excluded_non_arithmetic_and_RNG={k:v for k,v in counts['uncovered_operators'].items() if k!='aten.upsample_bicubic2d'},
        unclassified_operators=[])

def main():
    rows=[]
    for route in ROUTES:
        base=ROOT/'profiles_v4/DSW'/route/'rank00';done=read(base/'COMPLETE.json');row=done['rows'][0]
        raw=read(base/f'case{row["index"]:06d}.json')
        assert row['profile_output_max_error']<2e-4
        total=[review_counts(c) for cs in raw['full_total_counts'].values() for c in cs]
        for cs in raw['full_stage_counts'].values():
            for c in cs:review_counts(c)
        previous=read(ROOT/'profiles_v3/DSW'/route/'rank00/COMPLETE.json')['rows'][0]
        assert row['total']==previous['total'],'Capture-only version changed mathematical counts.'
        assert row['residual_registered_matrix_FLOPs']==0
        assert row['residual_scalar_estimated_FLOPs']>=0
        value=sum(c['covered_model_algorithmic_FLOPs'] for c in total)
        upper=sum(c['interpolation_unresolved_arithmetic_upper_bound'] for c in total)
        assert upper/value<.0001
        capture=row['candidate_capture']
        if route=='K32_MAIN':assert len(capture['candidate_behavior_trajectories'][0])==33
        if route=='BASE33_F':assert len(capture['actual_all_candidate_trajectories'])==33
        if route!='IL_BASE':assert len(capture['all_joint_scores'])==33
        rows.append(dict(route=route,source=ref(base/'COMPLETE.json'),
            covered_model_algorithmic_FLOPs=value,
            interpolation_unresolved_arithmetic_upper_bound=upper,
            maximum_relative_interpolation_uncertainty=upper/value,
            all_registered_matrix_breakdown_reconciled=True,
            compiled_uninstrumented_choice_and_output_parity=True,
            source_counts=ref(base/f'case{row["index"]:06d}.json')))
    header=Path('/usr/local/lib/python3.10/site-packages/torch/include/ATen/native/UpSample.h')
    save(ROOT/'acceptance/DSW_PROFILE_V4_ACCEPTED.json',dict(
        status='PASS_B21_S2_DSW_MATRIX_COVERAGE_SCALAR_ESTIMATES_EXPLICIT_SMALL_BOUND',time=stamp(),rows=rows,
        counter_sources=ref(ROOT/'manifests/COUNTER_SOURCE_V1.json'),
        cubic_definition_source=dict(path=str(header),sha256=sha(header),lines=[393,431]),
        interpolation_not_silently_zeroed=True,
        interpolation_is_a_conservative_logical_bound_not_a_vendor_instruction_census=True,
        random_generators_masks_and_constant_fill_separate_not_floating_MACs=True,
        scalar_special_function_and_fused_attention_estimates_are_not_hardware_measurements=True,
        compiler_disabled_only_for_separate_counting_not_formal_timing=True,
        full_128_scene_results_and_official_score_audit_still_required=True))
    print('B21_S2_DSW_FLOPS_COVERAGE_ACCEPTED',[(r['route'],r['covered_model_algorithmic_FLOPs']/1e12) for r in rows],flush=True)

if __name__=='__main__':main()
