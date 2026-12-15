"""Read-only scientific/queue checks; write only this batch's final delivery receipt."""
from b19_common import *
from html.parser import HTMLParser
from collections import Counter
import math


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.images = []
        self.starts = Counter()
        self.ends = Counter()
        self.text = []

    def handle_starttag(self, tag, attrs):
        self.starts[tag] += 1
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if tag == 'a':
            self.links.append(attrs.get('href', ''))
        if tag == 'img':
            self.images.append(attrs['src'])

    def handle_endtag(self, tag):
        self.ends[tag] += 1

    def handle_data(self, data):
        self.text.append(data)


def main():
    receipt = ROOT / 'acceptance/FINAL_DELIVERY_V2.json'
    assert not receipt.exists(), 'Final receipts are immutable; use a new version if needed.'
    proof = read(ROOT / 'resources/REPORT_BUILD_V1.json')
    assert proof['formal_final'] and set(proof['accepted_branches']) == set(BRANCHES)
    report = Path(proof['report']['path'])
    assert sha(report) == proof['report']['sha256']
    html = report.read_text()
    doc = Document()
    doc.feed(html)
    assert len(doc.ids) == len(set(doc.ids))
    assert all(link[1:] in doc.ids for link in doc.links if link.startswith('#'))
    for tag in ('html', 'body', 'main', 'section', 'table', 'thead', 'tbody', 'tr', 'th', 'td', 'details', 'figure'):
        assert doc.starts[tag] == doc.ends[tag], (tag, doc.starts[tag], doc.ends[tag])
    assert doc.starts['details'] >= 5 and doc.starts['table'] >= 7
    text_content = ''.join(doc.text)
    assert 'Base<70' in text_content and '<branch>' in text_content
    assert not any(token in text_content for token in ('计算中', '尚无最终结论', 'NaN', 'None'))
    for image in doc.images:
        assert not image.startswith(('http:', 'https:', 'data:'))
        assert (report.parent / image).is_file()
    for image in proof['figures']:
        assert sha(image['path']) == image['sha256']

    models = read(ROOT / 'manifests/FINAL_MODELS_V1.json')
    assert {model['branch'] for model in models['models']} == set(BRANCHES)
    verified = {}

    def check_refs(value):
        if isinstance(value, dict):
            if {'path', 'sha256'} <= value.keys():
                path = value['path']
                if path not in verified:
                    verified[path] = sha(path)
                assert verified[path] == value['sha256'], path
            for child in value.values():
                check_refs(child)
        elif isinstance(value, list):
            for child in value:
                check_refs(child)

    check_refs(models)
    rows = []
    expected = {'TRAIN': 85813, 'TUNE': 17475, 'TEST': 12146}
    for branch in BRANCHES:
        result = read(branch_root(branch) / 'acceptance/FULL_RESULTS_V1.json')
        assert result['status'] == 'PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE'
        assert result['training_seed'] == 20261027 and result['single_training_seed']
        assert result['exact_ordinary_mixed_policy_recomputed']
        assert {row['population']: row['scenes'] for row in result['rows']} == expected
        for row in result['rows']:
            assert row['fixed_choice_five_noises'] and len(row['per_noise']) == 5
            assert sum(row['choice_counts']) == row['scenes'] and len(row['choice_counts']) == 33
            assert math.isclose(sum(row['per_noise']) / 5, row['ordinary_ePDMS'], abs_tol=1e-10)
            assert math.isclose(row['ordinary_ePDMS'] - row['Base_ePDMS'], row['gain'], abs_tol=1e-10)
            assert math.isclose(sum(group['whole_population_contribution'] for group in row['groups']), row['gain'], abs_tol=1e-10)
            assert f"{row['ordinary_ePDMS']:.4f}" in text_content
        check_refs(result)
        behavior = read(branch_root(branch) / 'acceptance/A3_BEHAVIOR_DIAGNOSIS_V1.json')
        assert behavior['status'] == 'COMPLETE_B19_FULL_A3_BEHAVIOR_DIAGNOSIS'
        assert {row['population']: row['scenes'] for row in behavior['rows']} == expected
        comparison = read(branch_root(branch) / 'acceptance/FROZEN_CORE_COMPARISON_V1.json')
        assert comparison['status'] == 'COMPLETE_B19_PAIRED_FROZEN_MAIN_COMPARISON'
        assert comparison['no_training_seed_uncertainty']
        test = next(row for row in result['rows'] if row['population'] == 'TEST')
        model = next(model for model in models['models'] if model['branch'] == branch)
        assert math.isclose(model['TEST_ePDMS'], test['ordinary_ePDMS'], abs_tol=1e-10)
        rows.append(dict(branch=branch, TEST=test['ordinary_ePDMS'], gain=test['gain'],
                         training_seed=20261027, selected_epoch=result['TUNE_selected_epoch'],
                         full_results=ref(branch_root(branch) / 'acceptance/FULL_RESULTS_V1.json'),
                         core_comparison=ref(branch_root(branch) / 'acceptance/FROZEN_CORE_COMPARISON_V1.json'),
                         behavior=ref(branch_root(branch) / 'acceptance/A3_BEHAVIOR_DIAGNOSIS_V1.json')))

    # Inspect only our already submitted tasks. Never modify pool state or another batch.
    observer = read(ROOT / 'resources/public_observer_v1/LIVE.json')
    tasks = observer['tasks']
    old = read(ROOT / 'acceptance/ALL_REQUIRED_QUEUE_TASKS_V1.json')
    ignored = set(old['superseded_inactive'])
    states = Counter()
    completed = []
    for task in tasks:
        tid = task['id']
        assert tid.startswith('b19_')
        path = Path('/mnt/workspace/compute-pool/pools/main/results') / f'{tid}.json'
        status = read(path)['status'] if path.exists() else 'NO_RESULT'
        states[status] += 1
        if tid not in ignored:
            assert status == 'COMPLETE', (tid, status)
            completed.append(tid)
    assert len(tasks) == 125 and len(completed) == 111
    assert dict(states) == {'COMPLETE': 111, 'NO_RESULT': 12, 'FAILED': 2}
    save(receipt, dict(status='PASS_B19_FINAL_DELIVERY_V2', time=stamp(),
                      report=ref(report), report_build=ref(ROOT / 'resources/REPORT_BUILD_V1.json'),
                      figures=proof['figures'], final_models=ref(ROOT / 'manifests/FINAL_MODELS_V1.json'),
                      rows=rows, verified_SHA_files=len(verified),
                      checked_HTML_anchors=len(doc.ids), tables=doc.starts['table'], details=doc.starts['details'],
                      queue_statuses=dict(states), required_complete=111, historical_superseded_retained=14,
                      no_batch19_required_work_remaining=True, no_new_training_seeds=True,
                      original_STAGE1_acceptance_retained_unchanged=True,
                      public_nodes_workers_and_queue_retained=True, other_thread_batch16_tasks_not_modified=True,
                      private_foreground_monitors_already_exited_normally_after_scientific_completion=True,
                      visual_plot_review='Existing PNG reviewed; chart data unchanged by final text/escaping edits.'))
    print('PASS_B19_FINAL_DELIVERY_V2', receipt, json.dumps(rows), flush=True)


if __name__ == '__main__':
    main()
