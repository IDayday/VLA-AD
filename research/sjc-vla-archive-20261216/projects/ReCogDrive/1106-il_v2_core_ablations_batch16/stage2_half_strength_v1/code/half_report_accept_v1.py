"""Independent numerical/HTML acceptance; atomic additive report promotion."""
from half_common_v1 import *
from html.parser import HTMLParser
from collections import Counter
import base64


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.anchors, self.images = [], [], []
        self.tables = self.folds = 0

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if d.get('id'):
            self.ids.append(d['id'])
        if tag == 'a' and d.get('href', '').startswith('#'):
            self.anchors.append(d['href'][1:])
        if tag == 'img':
            self.images.append(d)
        self.tables += tag == 'table'
        self.folds += tag == 'details'


def main():
    import numpy as np
    staged = read(ROOT / 'acceptance/HALF_REPORT_STAGED_V2.json')
    assert staged['status'] == 'STAGED_S225_ADDITIVE_CHAPTER'
    for key in ['report', 'normalized', 'figure', 'generator',
                'prior_native_acceptance', 'prior_report_archive', 'prior_staging',
                'interpretation_generator']:
        assert ref(staged[key]['path']) == staged[key]
    visual = read(ROOT / 'acceptance/HALF_FIGURE_VISUAL_REVIEW_V1.json')
    assert visual['status'] == 'PASS_S225_FIGURE_ACTUALLY_VIEWED'
    assert visual['actually_viewed'] and visual['figure'] == staged['figure']
    old = Path(staged['prior_report_archive']['path']).read_text()
    text = Path(staged['report']['path']).read_text()
    before, rest = text.split('<section id="half-strength">', 1)
    section, after = rest.split('<section id="repeat">', 1)
    nav = '<a href="#half-strength">干预力度减半对照</a>'
    restored = (before + '<section id="repeat">' + after).replace(nav, '', 1)
    assert restored == old, 'All earlier research sections and images must be preserved exactly.'
    doc, previous = Document(), Document()
    doc.feed(text)
    previous.feed(old)
    assert len(doc.ids) == len(set(doc.ids)) and set(doc.anchors) <= set(doc.ids)
    assert doc.tables == previous.tables + 4 and doc.folds == previous.folds + 3
    hashes = lambda images: Counter(hashlib.sha256(base64.b64decode(
        image['src'].split(',', 1)[1])).hexdigest() for image in images)
    assert hashes(doc.images) == hashes(previous.images) + Counter([staged['figure']['sha256']])
    result = read(staged['normalized']['path'])
    assert result['status'] == 'PASS_S225_EXACT_MATCHED_HALF_STRENGTH_COMPARISON'
    assert result['no_automatic_main_promotion'] and result['one_training_seed'] == 20261027
    for key in ['main', 'scientific_acceptance', 'main_config', 'half_config', 'figure', 'code',
                'teacher_identity_audit', 'actual_prediction_audit', 'first_actual16_epoch_audit']:
        assert ref(result[key]['path']) == result[key]
    assert read(result['actual_prediction_audit']['path'])['actual_shape'] == [115434, 33, 8, 3]
    assert read(result['first_actual16_epoch_audit']['path'])['rank_count'] == 16
    assert result['exact_teacher_indices_and_order'] and result['no_double_scaling']
    accepted = read(result['scientific_acceptance']['path'])
    assert accepted['status'] == 'PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
    assert accepted['nominal_lambda'] == .5 and accepted['effective_alpha'] == 1.
    assert accepted['effective_cap_D0'] == 1. and accepted['actual_main_bank_scaled_only']
    main_bank = read(result['main']['path'])
    assert main_bank['dose'] == 1. and main_bank['TEST'] == 91.03649903172263
    cfg = read(result['half_config']['path'])
    original_cfg = read(result['main_config']['path'])
    assert np.array_equal(np.load(read(cfg['behavior_teacher'])['teacher_final']['path'])['indices'],
                          np.load(read(original_cfg['behavior_teacher'])['teacher_final']['path'])['indices'])
    assert cfg.get('delta_multiplier', 1.) == 1.
    library = read(cfg['ablation_library']['path'])
    actual = np.load(library['artifact']['path'])['delta']
    original = np.load(read(main_bank['config']['path'])['delta_path'], mmap_mode='r')[0]
    assert actual.shape == (33, 384) and np.array_equal(actual, original * np.float32(.5))
    assert np.count_nonzero(actual[0]) == 0
    expected_counts = {'TRAIN': [4234, 17277, 64302], 'TUNE': [976, 3594, 12905],
                       'TEST': [1251, 2643, 8252]}
    for row, pop, count in zip(result['populations'], ['TRAIN', 'TUNE', 'TEST'],
                               [85813, 17475, 12146]):
        assert row['population'] == pop and row['scenes'] == count
        for key in ['main_metric', 'half_metric']:
            assert ref(row[key]['path']) == row[key]
        half_metric, main_metric = read(row['half_metric']['path']), read(row['main_metric']['path'])
        half, main = np.load(half_metric['result']['path']), np.load(main_metric['result']['path'])
        assert np.array_equal(half['indices'], main['indices'])
        assert np.array_equal(half['indices'], np.asarray(row['indices']))
        assert np.array_equal(half['Base_per_noise'], main['Base_per_noise'])
        assert np.isfinite(half['selected_per_noise']).all()
        assert half['selected_per_noise'].shape == (count, 5)
        diff = (half['selected_per_noise'] - main['selected_per_noise']).mean(1)
        base = main['Base_per_noise'].mean(1)
        assert abs(float(diff.mean()) - row['mean_half_minus_main']) < 1e-9
        for key, z in [('half', half), ('main', main)]:
            assert abs(float(z['selected_per_noise'].mean()) - row[f'{key}_ePDMS']) < 1e-9
            assert np.max(abs(z['selected_per_noise'].mean(0) -
                              np.asarray(row[f'{key}_per_noise']))) < 1e-9
            assert f'{row[f"{key}_ePDMS"]:.4f}' in section
            oracle = row[f'{key}_oracle']
            assert ref(oracle['result']['path']) == oracle['result']
            oracle_z = np.load(oracle['result']['path'])
            assert np.array_equal(oracle_z['indices'], z['indices'])
            assert abs(float(oracle_z['selected_ePDMS'].mean()) - oracle['Oracle_ePDMS']) < 1e-9
        masks = [base < 70, (base >= 70) & (base <= 90), base > 90]
        assert [int(mask.sum()) for mask in masks] == expected_counts[pop]
        for entry, mask in zip(row['groups'], masks):
            assert entry['scenes'] == int(mask.sum())
            assert abs(entry['half_minus_main'] - float(diff[mask].mean())) < 1e-9
            assert abs(entry['half_minus_main_contribution'] - float(diff[mask].sum()/count)) < 1e-9
            for key, z in [('half', half), ('main', main)]:
                change = z['selected_per_noise'].mean(1) - base
                assert abs(entry[key]['delta_Base'] - float(change[mask].mean())) < 1e-9
                assert abs(entry[key]['contribution'] - float(change[mask].sum()/count)) < 1e-9
        assert abs(sum(g['half_minus_main_contribution'] for g in row['groups']) -
                   row['mean_half_minus_main']) < 1e-9
    assert abs(result['populations'][-1]['mean_half_minus_main'] - accepted['main_TEST_delta']) < 1e-9
    assert np.max(abs(np.asarray(result['populations'][-1]['session_paired_95CI']) -
                      np.asarray(accepted['TEST_session_paired_95pct']))) < 1e-9
    prior = read(staged['prior_native_acceptance']['path'])
    assert prior['report'] == staged['previous_report']
    target = Path(prior['report']['path'])
    assert ref(target) == staged['previous_report']
    for path, digest in read(ROOT / 'source_audit/prior_native_accepted/SIX_GROUPS_FINAL_ACCEPTANCE_V1.json') \
            .get('stage1_supporting_reports_unchanged', {}).items():
        assert sha(path) == digest
    original_acceptance = read(B16 / 'stage2_native_posttraining_v1/source_audit/'
                               'prior_accepted_report/COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json')
    for path, digest in original_acceptance['stage1_supporting_reports_unchanged'].items():
        assert sha(path) == digest
    temp = target.with_name(target.name + '.half-accepted.tmp')
    assert not temp.exists()
    temp.write_bytes(Path(staged['report']['path']).read_bytes())
    os.replace(temp, target)
    save(ROOT / 'acceptance/HALF_STRENGTH_AND_COMBINED_REPORT_ACCEPTANCE_V1.json',
         dict(status='PASS_S225_FULL_WORKFLOW_AND_COMBINED_REPORT',
              report=ref(target), previous_accepted_report=staged['previous_report'],
              final_staging=ref(ROOT / 'acceptance/HALF_REPORT_STAGED_V2.json'),
              source_generator=staged['generator'],
              interpretation_generator=staged['interpretation_generator'],
              previous_report_archive=staged['prior_report_archive'],
              native_acceptance=staged['prior_native_acceptance'],
              scientific_acceptance=result['scientific_acceptance'],
              normalized=staged['normalized'], figure=staged['figure'],
              visual=ref(ROOT / 'acceptance/HALF_FIGURE_VISUAL_REVIEW_V1.json'),
              validation_code=ref(__file__), earlier_sections_and_figures_byte_preserved=True,
              full_TRAIN_TUNE_TEST_five_noises=True, single_training_seed=20261027,
              main_unchanged=True, tables=doc.tables, folds=doc.folds,
              original_six_nodes_and_public_workers_retained=True))
    print('S225_AND_FULL_COMBINED_REPORT_ACCEPTED', flush=True)


if __name__ == '__main__':
    main()
