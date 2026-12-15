"""Independently check and promote only this visual section, with SHA race guard."""
from vis_common_v1 import *
import re


def main():
    proof = read(ROOT / 'analysis/report_v1/STAGED.json')
    assert proof['status'] == 'STAGED_VISUAL_REPORT_REQUIRES_INDEPENDENT_QA'
    for key in ['report', 'backup', 'staged', 'costs']:
        assert ref(proof[key]['path']) == proof[key], (key, 'source changed; regenerate a fresh stage rather than overwrite')
    report = Path(proof['report']['path']); original = report.read_text()
    staged = Path(proof['staged']['path']).read_text()
    assert staged.replace(proof['block'], '', 1).replace(proof['nav_add'], '', 1) == original
    assert staged.count('id="visual-scene-ablation"') == 1
    assert 'href="#visual-scene-ablation"' in staged
    for evidence in proof['evidence']:
        for key in ['science', 'raw']:
            assert ref(evidence[key]['path']) == evidence[key]
        value = read(evidence['science']['path'])
        assert value['status'] == 'PASS_VISUAL_F_FULL_SCIENTIFIC_AND_COURSE_ACCEPTANCE'
        assert len(value['rows']) == 3 and len(value['all_five_TUNE_epochs']) == 5
        for row in value['rows']:
            assert f'{row["ePDMS"]:.4f}' in proof['block']
        raw = read(evidence['raw']['path'])
        assert raw['status'] == 'PASS_AMENDED_RAW_E2E_AND_TRUE_EPDMS'
        assert len(raw['replicas']) == 16 and raw['record']['scenes'] == 128
        assert raw['five_noise_output_validation'] and raw['single_original_visual_forward_per_request']
        for label in ['P50', 'P95']:
            assert f'{raw["record"]["latency_ms"][label]:.2f}' in proof['block']
    costs = read(proof['costs']['path'])
    assert costs['status'] == 'PASS_VISUAL_ABLATION_ACTUAL_TASK_COST_LEDGER'
    flopref = costs['F_model_logical_FLOPs_review']
    assert ref(flopref['path']) == flopref
    flopreview = read(flopref['path'])
    assert flopreview['status'] == 'PASS_DECLARED_SHORT_PROBE_ARITHMETIC_COVERAGE_AND_SHAPE_EXTRAPOLATION'
    for row in flopreview['rows']:
        assert f'{row["F_course_model_algorithmic_PFLOPs"]:.4f}' in proof['block']
        assert ref(row['scientific_acceptance']['path']) == row['scientific_acceptance']
    reviewed = read(costs['reviewed_failures']['path'])
    assert ref(costs['reviewed_failures']['path']) == costs['reviewed_failures']
    assert all(r['state'] in ['COMPLETE', 'FAILED'] for r in costs['rows'])
    assert {r['task'] for r in costs['rows'] if r['state'] == 'FAILED'} <= set(reviewed['reviewed_tasks'])
    assert all(r['allocated_GPU_hours'] >= 0 for r in costs['rows'])
    for target in re.findall(r'href="#([^"]+)"', proof['block'] + proof['nav_add']):
        assert 'id="' + target + '"' in staged
    # One final content identity check immediately before the atomic promotion.
    assert ref(report) == proof['report']
    temp = report.with_name(report.name + '.visual.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(staged); os.replace(temp, report)
    assert ref(report)['sha256'] == proof['staged']['sha256']
    save(ROOT / 'acceptance/FINAL_DELIVERY_V1.json', dict(status='PASS_B16_K32_BOTH_VISUAL_ABLATIONS_FULL_DELIVERY',
        time=stamp(), all_required_work_complete=True, report=ref(report), backup=proof['backup'],
        evidence=proof['evidence'], costs=proof['costs'], independent_numbers_sources_and_preservation_QA=True,
        K23_B21_CPT_delivery_not_implied=True, no_global_worker_or_scheduler_change=True))
    print('VISUAL_BOTH_FULL_ABLATIONS_REPORT_DELIVERED', flush=True)


if __name__ == '__main__':
    main()
