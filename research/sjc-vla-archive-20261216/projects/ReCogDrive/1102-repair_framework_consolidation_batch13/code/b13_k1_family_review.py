"""DSW CPU audit of a completed K1 scorer family, without running inference."""
from b13_common import *
from b13_k1_workflow import BASE, WF, FAMILIES, DOSES, SEEDS, config, check
import argparse


def main(a):
    pack_path = WF / 'score_packs/first_by_family' / a.family / 'COMPLETE.json'
    pack = read(pack_path)
    assert pack['status'] == 'COMPLETE_B13_K1_FIRST_FAMILY_SCORE_PACK'
    assert pack['family'] == a.family and len(pack['models']) == 3
    assert pack['original_configuration_initialization_data_and_budget_unchanged']
    assert pack['same_original_scorer_code'] == ref(ROOT / 'frozen_code/r126/b13_v1_score.py')
    correction = read(BASE / 'summary_correction_v1/ACCEPTANCE.json')
    assert correction['status'] == 'PASS_B13_K1_LIBRARY_SUMMARY_CORRECTION_ONLY'
    models = []
    scorer_weights = []
    for dose in DOSES:
        cfg = read(config(a.family, dose, SEEDS[0]))
        model = check(cfg)  # Recomputes all selected scores from actual feedback.
        assert model in pack['models']
        for row in model['rows']:
            assert ref(row['source']['path']) == row['source']
            result = read(row['source']['path'])['result']
            assert ref(result['path']) == result
        for epoch in range(1, 5):
            done = read(WF / 'runs' / cfg['name'] / f'formal/epoch{epoch}/COMPLETE.json')
            assert ref(done['weights']['path']) == done['weights']
        scorer_weights.append(dict(model=cfg['name'], weights=[
            ref(WF / 'scorers' / cfg['name'] / f'formal/epoch{epoch}/weights.pt')
            for epoch in range(5)]))
        models.append(model)
    selected = max(models, key=lambda row: (row['TUNE'], -row['dose']))
    out = BASE / 'engineering' / ('FIRST_' + a.family.upper() + '_FAMILY_RAW_SCORE_REVIEW.json')
    atomic(out, dict(status='PASS_B13_K1_FIRST_FAMILY_INDEPENDENT_RAW_SCORES', time=stamp(),
        family=a.family, models=models, TUNE_best_dose=selected['dose'],
        pack=ref(pack_path), correction=ref(BASE / 'summary_correction_v1/ACCEPTANCE.json'),
        scorer_weight_snapshots=scorer_weights,
        only_first_training_seed=True, reviewed_family_only=True,
        no_early_conclusion_about_all_K1_variants=True,
        no_inference_or_training_run_by_review=True), True)
    print('K1_FIRST_FAMILY_REVIEW_PASS', a.family, 'TUNE_dose', selected['dose'], flush=True)
    for model in models:
        row = next(r for r in model['rows'] if r['main'] and r['population'] == 'TEST')
        print(model['name'], 'E' + str(model['epoch']), 'TEST', row['PDMS'], 'delta', row['delta'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', choices=FAMILIES, required=True)
    main(parser.parse_args())
