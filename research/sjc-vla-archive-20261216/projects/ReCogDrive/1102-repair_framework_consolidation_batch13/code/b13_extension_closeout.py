"""Additive delivery receipt for the later K9/K10 and native K1 requests.

Run on DSW CPU only after the existing scientific and report gates pass.  This
does not submit jobs, change scheduling, stop processes, or rewrite the original
Batch13 acceptance and its historical document recovery ledger.
"""
from b13_common import *
from b13_final_scope_acceptance import html_checked


def checked(path, status):
    value = read(path)
    assert value['status'] == status, (path, value.get('status'))
    return value


def check_reference(value):
    assert ref(value['path']) == value, value['path']


def main():
    base = ROOT / 'stage10_single_expert_control_v1'
    ext = ROOT / 'stage4_il_v1_clean/extension_K9_K10_v1'
    original = ref(ROOT / 'ACCEPTANCE.json')
    original_value = checked(original['path'], 'PASS_B13_FINAL_USER_SCOPE_SCIENCE_AND_REBUILT_DELIVERY')
    extension = checked(ext / 'ACCEPTANCE.json', 'PASS_B13_IL_V1_K9_K10_FULL_THREE_SEED_EXTENSION')
    assert len(extension['models']) == 10
    merge = checked(ext / 'report_merge_v1/REPORT_MERGE_ACCEPTANCE.json', 'PASS_B13_IL_V1_K9_K10_MERGED_ORIGINAL_REPORT')
    for key in ['backup', 'expanded_selection', 'statistics', 'original_recovery_ledger_unchanged']:
        check_reference(merge[key])
    assert merge['before']['sha256'] == merge['backup']['sha256']
    old_receipts = original_value['current_compute_scope']['accepted_scientific_receipts']
    for row in old_receipts:
        check_reference(row['source'])
    k1 = checked(base / 'ACCEPTANCE.json', 'PASS_B13_K1_NATIVE_RL_COMPLETE_COMPARISON')
    assert len(k1['models']) == 25 and len(k1['groups']) == 5
    assert {row['family'] for row in k1['groups']} == {'mean', 'centroid', 'ot', 'mlp256', 'mlp512'}
    assert all(len(row['models']) == 3 for row in k1['groups'])
    report = checked(base / 'REPORT_DELIVERY.json', 'PASS_B13_K1_NATIVE_COMPLETE_REPORT_DELIVERY')
    for key in ['source', 'statistics', 'diagnostics', 'summary_correction']:
        check_reference(report[key])
    assert report['source'] == ref(base / 'ACCEPTANCE.json')
    dsw = checked(base / 'dsw_execution_v1/COMPLETE.json', 'PASS_B13_K1_DSW_SINGLE_CARD_TASK_WAVE')
    # The execution receipt is retained in addition to the queue's owner proof;
    # single-card engineering must never silently consume an exclusive DLC pod.
    migrated = read(ROOT / 'resources/submissions/r132_DSW_single_card.json')
    tasks = migrated['tasks']
    assert dsw['tasks'] == tasks
    dsw_owners = []
    for entry in tasks:
        ident = entry if isinstance(entry, str) else entry['id']
        spec = read(POOL / 'tasks' / (ident + '.json'))
        assert spec['resources']['gpu_count'] == 1
        assert spec['execution_location'] == 'DSW_SINGLE_CARD_ONLY'
        assert all(pod.startswith('dsw-') for pod in spec['allowed_pods'])
        receipt = read(POOL / 'results' / (ident + '.json'))
        assert receipt['status'] == 'COMPLETE'
        assert receipt['owner']['pod'].startswith('dsw-')
        dsw_owners.append(dict(task=ident, pod=receipt['owner']['pod']))
    assert len(dsw_owners) == 5
    reports = [
        html_checked(merge['artifact'], ['K9', 'K10', 'K32', '91.7003']),
        html_checked(report['report'], ['92.4074', 'MLP256', 'MLP512', 'Oracle', 'TRAIN', 'TUNE', 'TEST']),
    ]
    assert ref(ROOT / 'ACCEPTANCE.json') == original
    output = dict(
        status='PASS_B13_LATER_EXTENSIONS_SCIENCE_AND_DOCUMENT_DELIVERY', time=stamp(),
        original_scope_acceptance_retained=original,
        original_scientific_receipts_unchanged=len(old_receipts),
        IL_v1_K9_K10_acceptance=ref(ext / 'ACCEPTANCE.json'),
        IL_v1_expanded_selection=ref(ext / 'EXPANDED_MAIN_SELECTION.json'),
        IL_v1_report_merge=ref(ext / 'report_merge_v1/REPORT_MERGE_ACCEPTANCE.json'),
        native_RL_K1_acceptance=ref(base / 'ACCEPTANCE.json'),
        native_RL_K1_report=ref(base / 'REPORT_DELIVERY.json'),
        DSW_single_card_execution=ref(base / 'dsw_execution_v1/COMPLETE.json'),
        DSW_single_card_owners=dsw_owners, reports=reports,
        instances_residents_and_shared_queue_retained=True,
        no_runtime_or_queue_mutation=True,
        TEST_repeatedly_observed_not_new_blind_evaluation=True,
    )
    atomic(ROOT / 'resources/LATER_EXTENSIONS_DELIVERY_ACCEPTANCE.json', output, True)
    print('B13_LATER_EXTENSIONS_DELIVERY_ACCEPTED', flush=True)


if __name__ == '__main__':
    main()
