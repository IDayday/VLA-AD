"""Independent report QA, preserving earlier B16 content and all release gates."""
from cpt_common_v1 import *
import re


def main():
    proof = read(ROOT / 'acceptance/REPORT_STAGED_V1.json')
    assert proof['status'] == 'STAGED_CPT_MERGED_REPORT_REQUIRES_INDEPENDENT_QA'
    science = ROOT / 'acceptance/SCIENCE_COMPLETE_V1.json'
    assert read(science)['status'] == 'PASS_CPT_ALL_FOUR_COMPLETE_NATIVE_COURSES_AND_FULL_RESULTS'
    # Completion cannot bypass any scope added after the old B16 closeout.
    dependencies = [
        (W / '1113-minimal_repair_workflow_cost_batch21/stage2_inference_cost_v1/acceptance/FINAL_DELIVERY_V1.json', None),
        (W / '1113-minimal_repair_workflow_cost_batch21/acceptance/FINAL_DELIVERY_V2.json',
            'PASS_B21_TWO_FULL_MODELS_COSTS_AND_REPORT_DELIVERED'),
        (B16 / 'a5_k2_k3_extension_v1/acceptance/FINAL_DELIVERY_V1.json', None),
        (B16 / 'stage2_k32_visual_ablation_v1/acceptance/FINAL_DELIVERY_V2.json',
            'PASS_B16_K32_BOTH_VISUAL_ABLATIONS_FULL_DELIVERY')]
    for path, expected in dependencies:
        value = read(path)
        assert value['all_required_work_complete']
        assert value['status'].startswith('PASS')
        if expected:
            assert value['status'] == expected
    report = Path(proof['source_formal_report']['path'])
    for key in ['report', 'source_formal_report', 'backup', 'figure']:
        assert ref(proof[key]['path']) == proof[key], (key, 'Source changed; restage a new version.')
    previous = report.read_text()
    staged = Path(proof['report']['path']).read_text()
    begin = '<section id="long-budget-posttraining">'
    finish = '<section id="cost"'
    assert staged.count(begin) == 1 and staged.count(finish) == 1
    section = staged[staged.index(begin):staged.index(finish)]
    nav = '<a href="#long-budget-posttraining">充分预算后训练</a>'
    assert staged.replace(section, '', 1).replace(nav, '', 1) == previous
    experiments = ['S248', 'S249', 'S250', 'S251']
    sources = []
    for exp in experiments:
        root = ROOT / 'analysis' / exp
        selected = read(root / 'SELECTED_V1.json')
        outcome = read(root / 'OUTCOMES_V1.json')
        cost = read(root / 'COSTS_V1.json')
        metrics = read(root / 'TRAINING_METRICS_V1.json')
        assert selected['TEST_not_used'] and selected['no_unscored_checkpoint_excluded']
        assert metrics['status'] == 'PASS_CPT_DECLARED_TRAINING_METRICS_FROM_IMMUTABLE_RECEIPTS'
        assert metrics['optimizer_updates'] == selected['finished_budget_epochs'] * 1341
        assert metrics['selected_prefix']['updates'] == selected['chosen']['update']
        for row in outcome['rows']:
            assert f'{row["ePDMS"]:.4f}' in section
        for row in selected['complete_curve']:
            assert f'{row["ePDMS"]:.4f}' in section
        for scope in ['selected_training_prefix', 'whole_training_course', 'validation_and_final_evaluation']:
            assert f'{cost[scope]["GPU_hours"]:.3f}' in section
        assert f'{metrics["trainable_parameters"]/1e6:.3f}' in section
        sources.append(dict(experiment=exp, selection=ref(root / 'SELECTED_V1.json'),
            outcomes=ref(root / 'OUTCOMES_V1.json'), costs=ref(root / 'COSTS_V1.json'),
            training_metrics=ref(root / 'TRAINING_METRICS_V1.json')))
    for link in re.findall(r'href="#([^"]+)"', section + nav):
        assert 'id="' + link + '"' in staged
    assert 'data:image/png;base64,' in section
    save(ROOT / 'acceptance/REPORT_QA_V1.json', dict(
        status='PASS_CPT_REPORT_NUMBERS_LINKS_SOURCES_AND_PREVIOUS_BYTES',
        time=stamp(), staged=proof['report'], backup=proof['backup'], sources=sources,
        dependencies=[ref(p) for p, _ in dependencies], science=ref(science)))
    assert ref(report) == proof['source_formal_report']
    temporary = report.with_name(report.name + '.cpt.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(staged); os.replace(temporary, report)
    assert ref(report)['sha256'] == proof['report']['sha256']
    save(ROOT / 'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json', dict(
        status='PASS_CPT_ALL_FOUR_LONG_BUDGET_EXPERIMENTS', time=stamp(),
        all_required_work_complete=True, report=ref(report),
        science=ref(science), report_QA=ref(ROOT / 'acceptance/REPORT_QA_V1.json'),
        experiments=experiments, dependencies=[ref(p) for p, _ in dependencies],
        node_release_still_requires_actual_per_node_75pct_gate=True,
        no_global_worker_or_scheduler_change=True))
    print('CPT_ALL_FOUR_SCIENCE_COSTS_AND_REPORT_DELIVERED', flush=True)


if __name__ == '__main__':
    main()
