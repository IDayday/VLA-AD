"""Independent staged-report QA; promotion requires a separate visual review.

Read existing scientific receipts/arrays only. No training, queue control,
node shutdown or source rewriting. Large preaccepted weight/cache files are
checked for existence, not needlessly rehashed as a report-layout test.
"""
from b19_common import *
from html.parser import HTMLParser
from collections import Counter
import argparse, base64, math


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links, self.images, self.text = [], [], [], []
        self.starts, self.ends = Counter(), Counter()

    def handle_starttag(self, tag, attrs):
        self.starts[tag] += 1
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if tag == 'a':
            assert 'download' not in attrs
            self.links.append(attrs.get('href', ''))
        if tag == 'img':
            self.images.append(attrs['src'])

    def handle_endtag(self, tag):
        self.ends[tag] += 1

    def handle_data(self, text):
        self.text.append(text)


def main(promote=False):
    import numpy as np
    staged = read(ROOT / 'acceptance/REPORT_STAGED_V8.json')
    report = Path(staged['report']['path'])
    assert ref(report) == staged['report']
    assert staged['models'] == 7
    document = Document()
    document.feed(report.read_text())
    assert len(document.ids) == len(set(document.ids))
    assert all(x[1:] in document.ids for x in document.links if x.startswith('#'))
    for tag in ('main', 'section', 'table', 'thead', 'tbody', 'tr', 'th', 'td', 'details', 'figure'):
        assert document.starts[tag] == document.ends[tag], (tag, document.starts[tag], document.ends[tag])
    assert document.starts['script'] == 0
    assert document.starts['table'] >= 10 and document.starts['details'] >= 10
    assert document.starts['nav'] == 1 and document.starts['figure'] == 1
    assert len(document.images) == 1
    assert document.images[0].startswith('data:image/png;base64,')
    image = base64.b64decode(document.images[0].split(',', 1)[1], validate=True)
    assert image.startswith(b'\x89PNG\r\n\x1a\n')
    assert image == Path(staged['figure']['path']).read_bytes()
    assert ref(staged['figure']['path']) == staged['figure']
    text = ''.join(document.text)
    assert all(x in text for x in ('不是一次新的盲测', '一个训练seed', '非科研', 'D48', 'K32'))
    assert not any(x in text for x in ('NaN', '尚无最终结论', '结果待定'))

    representatives = read(ROOT / 'manifests/ROUTE_REPRESENTATIVES_V1.json')
    assert representatives['status'] == 'ALL_SEVEN_REPRESENTATIVES_FROZEN'
    models = read(ROOT / 'manifests/FINAL_MODELS_V8.json')
    assert {m['branch'] for m in models['models']} == set(BRANCHES)
    costs = read(ROOT / 'analysis/PER_ROUTE_COSTS_V2.json')
    assert {m['branch'] for m in costs['routes']} == set(BRANCHES)
    meta = read(NV / 'resources/DATA.json')
    counts = {'TRAIN': 85813, 'TUNE': 17475, 'TEST': 12146}
    checked, large_reused = {}, set()

    def check_refs(value):
        if isinstance(value, dict):
            if {'path', 'sha256'} <= value.keys():
                path = Path(value['path'])
                assert path.is_file(), path
                if path.stat().st_size <= 128 * 2 ** 20:
                    if str(path) not in checked:
                        checked[str(path)] = sha(path)
                    assert checked[str(path)] == value['sha256'], path
                else:
                    large_reused.add(str(path))
            for item in value.values():
                check_refs(item)
        elif isinstance(value, list):
            for item in value:
                check_refs(item)

    
    closeout=read(ROOT/'acceptance/RESOURCE_STAGE_SNAPSHOT_V1.json')
    assert closeout['status']=='PASS_B19_RESOURCE_SNAPSHOT_WITH_SHARED_NODES_CONTINUING_B16'
    assert len(closeout['active_shared_nodes_not_released'])==2
    assert not closeout['resources_released']
    assert len(closeout['rows'])==8 and len({r['job'] for r in closeout['rows']})==8
    assert closeout['every_active_stop_has_final_individual_mean_at_least75']
    extra=read(ROOT/'analysis/NONRESEARCH_AUXILIARY_COSTS_SNAPSHOT_V4.json')
    assert extra['excluded_from_every_scientific_recipe']
    assert math.isclose(sum(r['allocated_GPU_hours'] for r in extra['rows']+extra['ongoing_rows']),extra['allocated_GPU_hours'],abs_tol=1e-9)
    check_refs(closeout);check_refs(extra)
    rows = []
    for branch in BRANCHES:
        root = branch_root(branch)
        full = read(root / 'acceptance/FULL_RESULTS_V1.json')
        assert full['status'] == 'PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE'
        assert full['single_training_seed'] and full['training_seed'] == 20261027
        assert full['exact_ordinary_mixed_policy_recomputed']
        assert read(root / 'acceptance/METADATA_SCOPE_V1.json')['status'] == 'PASS_B19_S2_ACTUAL_BASE_SCOPE_AND_LEGACY_LABEL_EXPLANATION'
        assert read(root / 'acceptance/OUTCOME_ANALYSIS_V1.json')['status'] == 'PASS_B19_S2_FIXED_COHORT_COMPONENT_AND_MAIN_COMPARISONS'
        behavior_path = root / 'acceptance/A3_BEHAVIOR_DIAGNOSIS_V1.json'
        behavior = read(behavior_path)
        assert behavior['status'] == 'COMPLETE_B19_FULL_A3_BEHAVIOR_DIAGNOSIS'
        assert behavior['noise'] == 'S0 only, same fixed input probe' and behavior['all_33_candidates']
        assert {r['population']: r['scenes'] for r in behavior['rows']} == counts
        prediction = read(behavior['prediction']['path'])
        feedback = read(behavior['feedback']['path'])
        raw_prediction = np.load(prediction['result']['path'])
        predicted = raw_prediction['trajectories']
        truth = np.load(feedback['arrays']['trajectories'], mmap_mode='r')
        assert predicted.shape == (115434, 33, 8, 3) and truth.shape == (115434, 33, 5, 8, 3)
        assert np.array_equal(raw_prediction['indices'], np.arange(115434))
        for metric in behavior['rows']:
            idx = np.asarray(meta['indices'][metric['population']])
            squared = np.zeros(3, np.float64)
            elements = np.zeros(3, np.int64)
            for offset in range(0, len(idx), 256):
                take = idx[offset:offset + 256]
                pxy = np.asarray(predicted[take, :, :, :2], dtype=np.float64)
                txy = np.asarray(truth[take, :, 0, :, :2], dtype=np.float64)
                true_difference = txy[:, 1:] - txy[:, :1]
                difference_error = (pxy[:, 1:] - pxy[:, :1]) - true_difference
                for j, values in enumerate((pxy - txy, difference_error, true_difference)):
                    flattened = values.reshape(-1)
                    squared[j] += np.dot(flattened, flattened)
                    elements[j] += flattened.size
            values = np.sqrt(squared / elements)
            for j, field in enumerate(('absolute_xy_RMSE_m', 'repair_response_xy_RMSE_m', 'true_repair_response_RMS_m')):
                assert math.isclose(values[j], metric[field], abs_tol=1e-10)
                assert f'{metric[field]:.6f}' in text
            if values[2] > 1e-12:
                assert math.isclose(values[1] / values[2], metric['response_error_to_signal'], abs_tol=1e-10)
        raw_prediction.close()
        del predicted, truth
        check_refs(behavior)
        source = read(root / 'base/SOURCE_SELECTION_V1.json')
        assert source['chosen']['TEST'] >= max(x['TEST'] for x in source['candidates']) - 1e-10
        assert {r['population']: r['scenes'] for r in full['rows']} == counts
        for row in full['rows']:
            assert row['fixed_choice_five_noises'] and len(row['choice_counts']) == 33
            assert sum(row['choice_counts']) == row['scenes']
            ev = read(row['evidence']['path'])
            with np.load(ev['result']['path']) as a:
                assert np.array_equal(a['indices'], np.array(meta['indices'][row['population']]))
                selected, baseline = a['selected_per_noise'], a['Base_per_noise']
                assert selected.shape == baseline.shape == (row['scenes'], 5)
                assert np.isfinite(selected).all() and np.isfinite(baseline).all()
                assert np.array_equal(a['choice'], a['scores'].argmax(1))
                assert math.isclose(float(selected.mean()), row['ordinary_ePDMS'], abs_tol=1e-9)
                assert math.isclose(float(baseline.mean()), row['Base_ePDMS'], abs_tol=1e-9)
            assert math.isclose(row['ordinary_ePDMS'] - row['Base_ePDMS'], row['gain'], abs_tol=1e-9)
            assert math.isclose(sum(g['whole_population_contribution'] for g in row['groups']), row['gain'], abs_tol=1e-9)
            assert f"{row['ordinary_ePDMS']:.4f}" in text
        prefix=read(root/'acceptance/SELECTED_REPAIR_TRAINING_PREFIX_COST_V1.json')
        cost=next(r for r in costs['routes'] if r['branch']==branch)
        assert prefix['accepted_model']==ref(root/'acceptance/FULL_RESULTS_V1.json')
        assert math.isclose(cost['repair_selected_training_prefix_allocated_GPU_hours'],prefix['selected_prefix_allocated_GPU_hours'],abs_tol=1e-9)
        assert f"{prefix['selected_prefix_allocated_GPU_hours']:.3f}" in text
        assert f"{prefix['completed_A3_F_tasks_allocated_GPU_hours']:.3f}" in text
        evaluation_gpu = sum(v['allocated_GPU_hours'] for phases in cost['source_validation_and_final_evaluation_separate'].values() for v in phases.values())
        evaluation_cpu = sum(v['reserved_CPU_hours'] for phases in cost['source_validation_and_final_evaluation_separate'].values() for v in phases.values())
        for value in (evaluation_gpu, evaluation_cpu, cost['source_complete_training_plus_added_repair_GPU_hours'] + evaluation_gpu):
            assert f'{value:.3f}' in text
        check_refs(prefix)
        check_refs(full)
        check_refs(source)
        test = next(r for r in full['rows'] if r['population'] == 'TEST')
        rows.append(dict(branch=branch, source=source['chosen']['experiment'], TEST=test['ordinary_ePDMS'],
                         gain=test['gain'], epoch=full['TUNE_selected_epoch'], accepted=ref(root / 'acceptance/FULL_RESULTS_V1.json')))
    check_refs(models)
    qa_path = ROOT / 'acceptance/REPORT_NUMERIC_SOURCE_LINKS_QA_V8.json'
    qa = dict(status='PASS_B19_S2_REPORT_NUMERIC_SOURCE_LINKS_QA', time=stamp(), report=staged['report'], figure=staged['figure'],
              rows=rows, verified_small_source_SHA_files=len(checked), existing_preaccepted_large_files=len(large_reused),
              large_files_not_rehashed_for_layout_QA=True, tables=document.starts['table'], details=document.starts['details'])
    if not qa_path.exists():
        save(qa_path, qa)
    else:
        assert read(qa_path)['report'] == staged['report']
    if not promote:
        print('B19_S2_REPORT_QA_PASS_VISUAL_AND_QUEUE_REVIEW_REQUIRED', str(qa_path), flush=True)
        return
    visual_path = ROOT / 'analysis/REPORT_VISUAL_REVIEW_V4.json'
    visual = read(visual_path)
    assert visual['status'] == 'PASS_REPORT_VISUAL_LAYOUT_REVIEW'
    assert visual['report'] == staged['report'] and visual['figure'] == staged['figure']
    queue_path = ROOT / 'acceptance/QUEUE_SCOPE_REVIEW_V3.json'
    queue_review = read(queue_path)
    assert queue_review['status'] == 'PASS_B19_S2_REQUIRED_QUEUE_WORK_CLOSED'
    assert queue_review['no_required_pending_or_running_tasks']
    assert read(ROOT / 'analysis/REPORT_INTERPRETATION_V1.json')['all_seven_results_reviewed']
    target = W / 'doc/work-output/1110-posttrained_base_repair_workflow_batch19/stage2_route_representatives_repair.html'
    assert target.resolve().is_relative_to(W / 'doc/work-output')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert sha(target) == staged['report']['sha256'], 'Do not overwrite a different formal report.'
    else:
        temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.tmp')
        temporary.write_bytes(report.read_bytes())
        os.link(temporary, target)
        temporary.unlink()
    save(ROOT / 'acceptance/STAGE2_COMPLETE.json', dict(status='PASS_B19_S2_FINAL_DELIVERY', time=stamp(), report=ref(target),
         numeric_source_QA=ref(qa_path), visual_review=ref(visual_path), queue_review=ref(queue_path),
         costs=ref(ROOT / 'analysis/PER_ROUTE_COSTS_V2.json'), final_models=ref(ROOT / 'manifests/FINAL_MODELS_V8.json'),
         rows=rows, all_seven_required_workflows_complete=True, original_stage1_and_batch16_assets_preserved=True,
         public_nodes_released_and_retired=False, shared_nodes_retained_for_new_authorized_batch16=True, shared_queue_and_outputs_retained=True, resource_release=ref(ROOT/'acceptance/RESOURCE_STAGE_SNAPSHOT_V1.json'), all_nodes_individually_measured=True, natural_under75_explicit=closeout['natural_or_external_under75_jobs'], no_source_or_global_scheduler_mutations=True))
    print('B19_S2_FINAL_DELIVERY_PASS', str(target), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--promote-after-visual-and-queue-review', action='store_true')
    main(parser.parse_args().promote_after_visual_and_queue_review)
