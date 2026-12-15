"""Independent paired comparison, declared cost closure and report-number acceptance."""
from b21_common_v1 import *
import subprocess
from html.parser import HTMLParser


def compare():
    import numpy as np
    models = {g: read(ROOT / 'acceptance' / (g + '.json')) for g in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']}
    populations = {}
    meta = read(NV / 'resources/DATA.json')
    for pop in ['TRAIN', 'TUNE', 'TEST']:
        refs = [models[g]['results'][pop]['source'] for g in models]
        records = [read(p['path']) for p in refs]
        packs = [np.load(r['result']['path']) for r in records]
        assert np.array_equal(packs[0]['indices'], packs[1]['indices'])
        difference = (packs[1]['selected_per_noise'] - packs[0]['selected_per_noise']).mean(1)
        row = dict(G1=records[0]['ePDMS'], G2=records[1]['ePDMS'],
            G2_minus_G1=float(difference.mean()), sources=refs)
        assert abs(row['G2_minus_G1'] - (row['G2'] - row['G1'])) < 1e-10
        if pop == 'TEST':
            sessions = np.asarray([meta['rows'][int(i)]['session'] for i in packs[0]['indices']])
            keys = np.unique(sessions)
            sums = np.asarray([difference[sessions == key].sum() for key in keys])
            counts = np.asarray([(sessions == key).sum() for key in keys])
            draw = np.random.default_rng(20261121).integers(0, len(keys), (5000, len(keys)))
            boot = sums[draw].sum(1) / counts[draw].sum(1)
            row['session_paired_95pct'] = np.quantile(boot, [.025, .975]).tolist()
        populations[pop] = row
    save(ROOT / 'analysis/PAIRED_COMPARISON_V1.json', dict(status='PASS_B21_PAIRED_FULL_POPULATIONS',
        time=stamp(), populations=populations, G2_minus_G1=True,
        interval_is_not_training_seed_variance=True, no_equivalence_margin_was_prespecified=True))


class Document(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids = []; self.hrefs = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if tag == 'a' and 'href' in attrs:
            self.hrefs.append(attrs['href'])


def main():
    for group in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']:
        assert read(ROOT / 'acceptance' / (group + '.json'))['status'] == 'PASS_B21_INDEPENDENT_FULL_MODEL_AND_ELEVEN_METRICS'
    assert read(ROOT / 'manifests/FINAL_MODELS.json')['status'] == 'PASS_B21_TWO_OWN_DEPLOYABLE_MODEL_BUNDLES'
    costs = ROOT / 'costs/PER_GROUP_TOTALS.json'
    if not costs.exists():
        subprocess.run([sys.executable, '-u', '-B', str(ROOT / 'code/b21_complete_costs_v1.py')], check=True)
    assert read(costs)['status'] == 'PASS_B21_DECLARED_COST_BOUNDARIES_WITH_EXPLICIT_CPU_LIMITS'
    compare()
    assert read(ROOT / 'engineering/TRAINING_COUNTER_REAL16_V1.json')['status'] == 'PASS_B21_TRUE16_A_F_GRADIENT_PARITY_AND_LOW_COUNTER_OVERHEAD'
    assert read(ROOT / 'engineering/SELECTED_G_REAL16_V1.json')['status'] == 'PASS_B21_ACTUAL16_ONLY_SELECTED_G5_AND_RAW_FEEDBACK'
    assert read(ROOT / 'engineering/F_CHOICES_REAL16_V1.json')['status'] == 'PASS_B21_ACTUAL16_F_CHOICES_E0_E4_PARITY'
    save(ROOT / 'acceptance/INSTRUMENTATION_OVERHEAD.json', dict(status='PASS_B21_COUNTER_OVERHEAD_AND_TRUE16_WEIGHT_PARITY',
        time=stamp(), source=ref(ROOT / 'engineering/TRAINING_COUNTER_REAL16_V1.json'),
        no_per_step_profiler_added=True, maximum_accepted_extra_fraction=.02,
        short_probes_and_acceptance_not_in_cold_method_cost=True))
    save(ROOT / 'acceptance/VALIDATION_EQUIVALENCE.json', dict(status='PASS_B21_SELECTED_G_AND_OFFICIAL_POLICY_EQUIVALENCE',
        time=stamp(), source=ref(ROOT / 'engineering/SELECTED_G_REAL16_V1.json'),
        source_F_choices=ref(ROOT / 'engineering/F_CHOICES_REAL16_V1.json'),
        original_G_runs_selected_branch_only=True, no_auxiliary_prefix_reuse=True))
    save(ROOT / 'acceptance/READY_FOR_FINAL_REPORT_V1.json', dict(status='PASS_B21_MODELS_RESULTS_COSTS_AND_DEPLOYMENT_READY',
        time=stamp(), costs=ref(costs), models=ref(ROOT / 'manifests/FINAL_MODELS.json'),
        comparison=ref(ROOT / 'analysis/PAIRED_COMPARISON_V1.json'),
        explicit_CPU_and_cold_wall_measurement_limits=True))
    subprocess.run([sys.executable, '-B', str(ROOT / 'code/b21_report_v3.py')], check=True)
    report = W / 'doc/work-output/1113-minimal_repair_workflow_cost_batch21/minimal_workflow_cost.html'
    content = report.read_text(); doc = Document(); doc.feed(content)
    assert len(set(doc.ids)) == len(doc.ids)
    assert all(h[1:] in doc.ids for h in doc.hrefs if h.startswith('#'))
    assert '正式验收版' in content and '计算进行中的证据草稿' not in content
    assert '待完整评价</td>' not in content and '>待测</td>' not in content
    for group in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']:
        proof = read(ROOT / 'acceptance' / (group + '.json'))
        for pop in ['TRAIN', 'TUNE', 'TEST']:
            assert f"{proof['results'][pop]['ePDMS']:.4f}" in content
    assert '总驻留参数／M' in content and 'Training FLOPs／PF' in content
    assert 'CPU实耗下界' in content and '冷启动墙钟' in content
    save(ROOT / 'analysis/REPORT_NUMBER_AND_LINK_AUDIT_V1.json', dict(status='PASS_B21_REPORT_CORE_NUMBERS_METRICS_AND_INTERNAL_LINKS',
        time=stamp(), report=ref(report), unique_ids=len(doc.ids), checked_hrefs=len(doc.hrefs),
        both_models_all_populations_checked=True, no_unfinished_results_substituted=True,
        cold_wall_and_CPU_limits_disclosed=True))
    save(ROOT / 'acceptance/FINAL_DELIVERY_V1.json', dict(status='PASS_B21_TWO_FULL_MODELS_COSTS_AND_REPORT_DELIVERED',
        time=stamp(), all_required_work_complete=True, report=ref(report),
        groups=[ref(ROOT / 'acceptance' / (g + '.json')) for g in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']],
        costs=ref(costs), models=ref(ROOT / 'manifests/FINAL_MODELS.json'),
        comparison=ref(ROOT / 'analysis/PAIRED_COMPARISON_V1.json'),
        report_audit=ref(ROOT / 'analysis/REPORT_NUMBER_AND_LINK_AUDIT_V1.json'),
        no_training_seed_stability_claim=True, no_hardware_exact_FLOPs_claim=True,
        explicit_CPU_lower_bound_and_non_contiguous_cold_wall_limits=True,
        can_enable_prepared_K2_K3=True, does_not_stop_or_release_any_node=True))
    print('B21_TWO_FULL_WORKFLOWS_AND_DECLARED_COST_REPORT_ACCEPTED', flush=True)


if __name__ == '__main__':
    main()
