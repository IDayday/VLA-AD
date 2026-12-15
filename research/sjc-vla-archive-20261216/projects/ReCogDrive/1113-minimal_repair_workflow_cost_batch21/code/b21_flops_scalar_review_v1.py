"""Offline correction for fused SDPA pointwise arithmetic omitted by matrix-only formulas."""
from b21_common_v1 import *
import copy
from fractions import Fraction


def corrected(counts):
    value = copy.deepcopy(counts)
    if value.get('fused_SDPA_pointwise_estimate_convention'):
        return value
    additions = {}
    for name, matrix in value['exact_registered'].items():
        if '_scaled_dot_product_' not in name or 'attention' not in name:
            continue
        backward = name.endswith('_backward')
        inputs = value['shapes'][name]['inputs']
        query, key, v = inputs[1:4] if backward else inputs[:3]
        d = query['shape'][-1]; dv = v['shape'][-1]
        assert d == key['shape'][-1]
        # The registered PyTorch formula includes two forward GEMMs and five
        # backward GEMMs (including score recomputation). Head widths are fixed
        # within these original DiT / scorer modules; only scene/sequence sizes vary.
        factor = 6 * d + 4 * dv if backward else 2 * (d + dv)
        positions = Fraction(matrix, factor)
        assert positions.denominator == 1, (name, matrix, factor)
        count = int(positions)
        arithmetic = (11 if backward else 6) * count
        additions[name] = dict(score_positions=count, query_head_width=d, value_head_width=dv,
            matrix_FLOPs_per_position=factor, estimated_extra_scalar_FLOPs=arithmetic)
        keyname = 'reviewed_fused_SDPA_backward_pointwise_estimate' if backward else 'reviewed_fused_SDPA_forward_pointwise_estimate'
        value['estimates'][keyname] = value['estimates'].get(keyname, 0) + arithmetic
    extra = sum(row['estimated_extra_scalar_FLOPs'] for row in additions.values())
    value['estimated_scalar_FLOPs'] += extra
    value['covered_FLOPs_including_estimates'] += extra
    value['fused_SDPA_scalar_review'] = dict(additions=additions, extra_estimated_scalar_FLOPs=extra,
        forward='6 scalar operations per attention-score position for scale and stable softmax',
        backward='11 scalar operations per score position, including probability recomputation and softmax/scale derivatives',
        estimate_not_exact_hardware_instructions=True,
        small_fused_bias_additions_and_masking_not_claimed_exact=True,
        registered_matrix_totals_unchanged=True)
    return value


def main():
    probes = {}
    for label, filename in [('A', 'A_DSW_FLOPS_V3.json'), ('F', 'F_DSW_PROFILE_V1.json'), ('GT', 'GT_DSW_PROFILE_V1.json')]:
        path = ROOT / 'engineering' / filename
        probes[label] = dict(source=ref(path), phases={phase: corrected(c) for phase, c in read(path)['phases'].items()})
    path = ROOT / 'engineering/CACHED_G_FLOPS_DSW_V1.json'
    probes['G'] = dict(source=ref(path), rows=[corrected(row['counts']) for row in read(path)['rows']])
    path = ROOT / 'engineering/F_FROZEN_POSITION_AND_INFERENCE_FLOPS_V1.json'
    value = read(path)
    probes['F_inference'] = dict(source=ref(path), counts=corrected(value['joint_F_including_position_and_proxy']))
    probes['F_position'] = dict(source=ref(path), counts=corrected(value['frozen_position_forward']))
    path = ROOT / 'engineering/RAW_FLOPS_DSW_V1.json'
    probes['raw'] = dict(source=ref(path), stages={k: [corrected(c) for c in values] for k, values in read(path)['stages'].items()})
    output = ROOT / 'flops/SHORT_PROBE_COUNTS_REVIEW_V2.json'
    if not output.exists():
        save(output, dict(status='PASS_OFFLINE_FUSED_SDPA_SCALAR_REVIEW', time=stamp(), probes=probes,
            MAC_FLOPs=2, no_formal_training_or_timing_repeated=True, original_counts_preserved=True,
            matrix_formulas_unchanged=True, no_hardware_FLOPs_claim=True,
            remaining_scalar_limits=['Fused bias additions/masking are not an exact instruction census',
                'Random numbers, copies, communication and CPU geometry/IO excluded',
                'Scalar special functions follow declared algorithmic-operation estimates, not device-cycle equivalence']))
    else:
        assert read(output)['probes'] == probes
    for group in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']:
        path = ROOT / group / 'costs/TRAINING_METRICS.json'
        dest = path.with_name('TRAINING_METRICS_FLOPS_REVIEW_V2.json')
        if not path.exists() or dest.exists():
            continue
        value = read(path)
        for row in value['rows']:
            delta = sum(c['fused_SDPA_scalar_review']['extra_estimated_scalar_FLOPs'] for c in probes[row['stage']]['phases'].values())
            row['estimated_training_loop_scalar_FLOPs'] += delta * 16 * row['global_optimizer_updates']
            row['training_FLOPs'] += delta * 16 * row['global_optimizer_updates']
            selected = row['selected_weight_training_prefix']
            selected['estimated_training_loop_scalar_FLOPs'] += delta * 16 * selected['updates']
            row['FLOPs_scope_review'] = ref(output)
            row['timing_updates_parameters_and_weights_unchanged_by_offline_review'] = True
        value.update(source_original_metrics=ref(path), offline_FLOPs_review=ref(output),
            no_new_model_or_training_run=True)
        save(dest, value)
    print('B21_FUSED_SDPA_SCALAR_COUNTS_REVIEWED',
        {k: {phase: c['fused_SDPA_scalar_review']['extra_estimated_scalar_FLOPs'] for phase, c in v['phases'].items()}
         for k, v in probes.items() if 'phases' in v}, flush=True)


if __name__ == '__main__':
    main()
