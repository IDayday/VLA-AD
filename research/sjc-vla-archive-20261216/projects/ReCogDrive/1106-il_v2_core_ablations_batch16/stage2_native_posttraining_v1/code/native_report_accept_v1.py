"""Independent extension QA; preserve every prior accepted report section."""
from native_common_v1 import *
from html.parser import HTMLParser
from collections import Counter
import base64


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.anchors, self.images = [], [], []
        self.tables = self.folds = 0

    def handle_starttag(self, tag, attrs):
        row = dict(attrs)
        if row.get('id'):
            self.ids.append(row['id'])
        if tag == 'a' and row.get('href', '').startswith('#'):
            self.anchors.append(row['href'][1:])
        if tag == 'img':
            self.images.append(row)
        if tag == 'table':
            self.tables += 1
        if tag == 'details':
            self.folds += 1


def main():
    setup('native_report_independent_QA')
    import numpy as np
    staged = read(ROOT / 'acceptance/NATIVE_REPORT_STAGED_V1.json')
    assert staged['status'] == 'STAGED_NATIVE_CHAPTER_IN_COMBINED_REPORT'
    assert ref(staged['report']['path']) == staged['report']
    assert ref(staged['generator']['path']) == staged['generator']
    archive = ROOT / 'source_audit/prior_accepted_report'
    prior = read(archive / 'COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json')
    old = (archive / 'ablation_comprehensive.html').read_text()
    assert hashlib.sha256(old.encode()).hexdigest() == prior['report']['sha256']
    text = Path(staged['report']['path']).read_text()
    before, rest = text.split('<section id="native-posttraining">', 1)
    native, after = rest.split('<section id="cost">', 1)
    added_nav = '<a href="#native-posttraining">常规参数后训练对照</a>'
    reconstructed = (before + '<section id="cost">' + after).replace(added_nav, '', 1)
    assert reconstructed == old, 'Every previous section must remain byte-identical.'
    doc, old_doc = Document(), Document()
    doc.feed(text)
    old_doc.feed(old)
    assert len(doc.ids) == len(set(doc.ids))
    assert set(doc.anchors) <= set(doc.ids)
    assert len(doc.images) == len(old_doc.images) + 1
    assert doc.tables > old_doc.tables and doc.folds >= old_doc.folds + 4
    assert 'position:fixed' in text and '<nav>' in text
    hashes = lambda images: Counter(hashlib.sha256(base64.b64decode(i['src'].split(',', 1)[1])).hexdigest() for i in images)
    assert hashes(doc.images) == hashes(old_doc.images) + Counter([staged['figures'][0]['sha256']])
    for source in staged['figures'] + [staged['normalized']]:
        assert ref(source['path']) == source
    visual = read(ROOT / 'acceptance/NATIVE_FIGURE_VISUAL_REVIEW_V1.json')
    assert visual['status'] == 'PASS_NATIVE_FULL_TUNE_FIGURE_ACTUALLY_VIEWED'
    assert visual['figure'] == staged['figures'][0] and visual['actually_viewed']
    normalized = read(staged['normalized']['path'])
    for key in ['cost_ledger', 'curve_quality_diagnostics', 'core_quality_alignment', 'actual_source_exposure']:
        assert ref(normalized[key]['path']) == normalized[key]
    alignment = read(normalized['core_quality_alignment']['path'])
    assert alignment['status'] == 'PASS_NATIVE_GROUPS_ALIGNED_TO_FROZEN_CORE_THRESHOLDS'
    assert ref(alignment['validation_code']['path']) == alignment['validation_code']
    assert ref(alignment['exact_original_core_group_source']['path']) == alignment['exact_original_core_group_source']
    assert alignment['no_total_score_or_checkpoint_or_model_or_policy_changed']
    assert alignment['populations']['TEST']['counts'] == [1251, 2643, 8252]
    assert len(alignment['rows']) == 24
    import pandas as pd
    original_base = {}
    for pop in ['TRAIN', 'TUNE', 'TEST']:
        frames = [pd.read_csv(IL / f'summary/{pop}/IL_BASE_S{j}.csv',
                    usecols=['index', 'score'], float_precision='round_trip').sort_values('index')
                  for j in range(5)]
        original_base[pop] = 100 * np.asarray([f.score.to_numpy() for f in frames]).T
    expected = ['S219', 'S220', 'S221', 'S222', 'S223', 'S224', 'S221_S10', 'S222_H25']
    assert [d['experiment'] for d in normalized['experiments']] == expected
    roles = read(ROOT / 'resources/NATIVE_FAMILY_ROLES_V1.json')
    assert roles['no_TEST_files_read'] and len(roles['families']) == 6
    for family in roles['families']:
        best = max(range(len(family['candidates'])), key=lambda j: (family['candidates'][j]['TUNE'], -j))
        assert family['representative'] == family['candidates'][best]['candidate']
    cases, initial_digests = [], []
    audit = read(ROOT / 'manifests/SOURCE_AUDIT_V1.json')
    for item in normalized['experiments']:
        exp, accepted, curve = item['experiment'], item['acceptance'], item['curve']
        path = ROOT / f'acceptance/{exp}_FULL_ACCEPTANCE_V1.json'
        assert read(path) == accepted
        assert accepted['status'] == 'PASS_NATIVE_UPDATED_MODEL_FULL_TRAIN_TUNE_TEST'
        assert accepted['training_seed'] == SEED and accepted['noise_count'] == 5
        assert ref(accepted['selection']['path']) == accepted['selection']
        assert read(accepted['selection']['path']) == curve
        assert curve['status'] == 'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE'
        assert not curve['decision_uses_TEST'] and curve['at_least_three_spaced_full_TUNE']
        assert curve['learning_rate_tail_completed']
        scores = [r['ePDMS'] for r in curve['curves']]
        assert accepted['selected_segment'] == int(np.argmax(scores))
        exposure=read(normalized['actual_source_exposure']['path']);profile=next(r for r in exposure['rows'] if r['experiment']==exp)
        assert profile['review']==accepted['selection'] and profile['selected_segment']==accepted['selected_segment']
        for domain in ['REAL','SYNTHETIC']:
            assert profile['all_completed_training'][domain]==sum(t['domain_exposure'][domain] for t in curve['training'])
        course=read(ROOT/f'manifests/{exp}_COURSE_V1.json')
        assert profile['selected_updated_checkpoint']['successful_update_examples']==curve['training'][accepted['selected_segment']]['updates']*course['global_batch']
        assert len(scores) >= 6
        assert ref(accepted['source_model']['path']) == accepted['source_model']
        model = read(accepted['source_model']['path'])
        assert ref(model['weights']['path']) == model['weights']
        assert model['world'] == 16 and model['all_rank_weights_equal']
        assert not model['engineering_only']
        scope = 'formal' if exp in ['S221_S10', 'S222_H25'] else read(ROOT / 'resources/ACTIVE_TRAINING_SCOPES_V1.json')[exp]
        initial = read(ROOT / f'runs/{exp}/{scope}/segment00/INITIALIZATION.json')
        assert initial['source'] == audit['IL_head']
        assert initial['seed'] == SEED and initial['trainable_parameters'] == 34329219
        assert initial['projector_trainable'] and initial['VLM_frozen']
        assert not initial['engineering_only']
        if curve['kind'] == 'GRPO':
            assert initial['reference_own_projector_frozen']
        initial_digests.append(initial['initial_actor_digest'])
        assert len(accepted['rows']) == 3
        for row, pop, count in zip(accepted['rows'], ['TRAIN', 'TUNE', 'TEST'], [85813, 17475, 12146]):
            assert row['population'] == pop and row['scenes'] == count
            assert ref(row['source']['path']) == row['source']
            metric = read(row['source']['path'])
            assert metric['status'] == 'PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION'
            assert metric['exact_actual_policy_joint_EC']
            assert metric['source_model'] == accepted['source_model']
            assert ref(metric['result']['path']) == metric['result']
            values = np.load(metric['result']['path'])
            assert values.shape == (count, 5) and np.isfinite(values).all()
            assert abs(float(values.mean()) - row['ePDMS']) < 1e-9
            assert np.max(abs(values.mean(0) - np.asarray(row['per_noise']))) < 1e-9
            assert abs(sum(g['contribution'] for g in row['quality_groups']) - row['delta_IL']) < 1e-9
            assert sum(g['scenes'] for g in row['quality_groups']) == count
            aligned = next(r for r in alignment['rows'] if r['experiment'] == exp and r['population'] == pop)
            assert aligned['source'] == row['source'] and aligned['scores'] == metric['result']
            quality = original_base[pop].mean(1)
            delta = (values - original_base[pop]).mean(1)
            masks = [quality < 70, (quality >= 70) & (quality <= 90), quality > 90]
            for group, mask in zip(aligned['groups'], masks):
                assert group['scenes'] == int(mask.sum())
                assert abs(group['mean_change'] - float(delta[mask].mean())) < 1e-9
                assert abs(group['contribution'] - float(delta[mask].sum() / count)) < 1e-9
            assert f"{row['ePDMS']:.4f}" in native
        cases.append(ref(path))
    assert len(set(initial_digests)) == 1, 'All eight runs must start at exactly the same original IL.'
    for path, digest in prior['stage1_supporting_reports_unchanged'].items():
        assert sha(path) == digest
    target = Path(prior['report']['path'])
    assert ref(target) == prior['report'], 'Do not overwrite an unreviewed concurrent edit.'
    temp = target.with_name(target.name + '.native-accepted.tmp')
    assert not temp.exists()
    temp.write_bytes(Path(staged['report']['path']).read_bytes())
    os.replace(temp, target)
    save(ROOT / 'acceptance/SIX_GROUPS_FINAL_ACCEPTANCE_V1.json', dict(
        status='PASS_NATIVE_SIX_LOGICAL_GROUPS_EIGHT_DECLARED_RUNS_AND_COMBINED_REPORT',
        report=ref(target), staged_report=staged['report'], previous_report=prior['report'],
        native_normalized=staged['normalized'], scientific_acceptances=cases,
        generator=staged['generator'], validation_code=ref(__file__),
        formal_core_quality_alignment=normalized['core_quality_alignment'],
        family_roles=ref(ROOT / 'resources/NATIVE_FAMILY_ROLES_V1.json'),
        native_visual=ref(ROOT / 'acceptance/NATIVE_FIGURE_VISUAL_REVIEW_V1.json'),
        previous_accepted_sections_and_figures_preserved_exactly=True,
        actual_native_full_TRAIN_TUNE_TEST_eight_runs=True,
        checkpoint_and_recipe_selection_full_TUNE_only=True,
        one_training_seed_only=True, tables=doc.tables, folds=doc.folds,
        original_six_nodes_and_public_workers_retained=True))
    print('NATIVE_SIX_GROUPS_AND_COMBINED_REPORT_ACCEPTED', target, flush=True)


if __name__ == '__main__':
    main()
