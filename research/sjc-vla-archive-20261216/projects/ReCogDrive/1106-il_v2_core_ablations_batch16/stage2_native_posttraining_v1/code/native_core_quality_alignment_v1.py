"""Recompute formal quality groups using the exact frozen core boundaries.

Initial native acceptance used >=90 for its auxiliary high-score diagnostic.
Those receipts remain unchanged; formal comparison uses <70, [70,90], >90.
All overall scores, checkpoint choices, training and generation remain intact.
"""
from native_common_v1 import *


def main():
    import numpy as np
    import pandas as pd
    out = ROOT / 'analysis/CORE_QUALITY_GROUP_ALIGNMENT_V1.json'
    assert not out.exists()
    base = {}
    sources = []
    populations = {}
    for pop in ['TRAIN', 'TUNE', 'TEST']:
        frames = []
        for noise in range(5):
            path = IL / f'summary/{pop}/IL_BASE_S{noise}.csv'
            f = pd.read_csv(path, usecols=['index', 'score'], float_precision='round_trip').sort_values('index')
            frames.append(f.score.to_numpy() * 100)
            sources.append(ref(path))
        base[pop] = np.asarray(frames).T
        quality = base[pop].mean(1)
        populations[pop] = dict(scenes=len(quality), exactly_90=int((quality == 90).sum()),
            counts=[int((quality < 70).sum()), int(((quality >= 70) & (quality <= 90)).sum()), int((quality > 90).sum())])
    prior = read(ROOT / 'source_audit/prior_accepted_report/COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json')
    core_source = prior['quality_groups']
    assert ref(core_source['path']) == core_source
    core = read(core_source['path'])
    for pop in populations:
        original = next(r for r in core['rows'] if r['group'] == 'MAIN' and r['population'] == pop)
        assert populations[pop]['counts'] == [g['scenes'] for g in original['groups']]
    rows = []
    for exp in ['S219', 'S220', 'S221', 'S222', 'S223', 'S224', 'S221_S10', 'S222_H25']:
        accepted = read(ROOT / f'acceptance/{exp}_FULL_ACCEPTANCE_V1.json')
        assert accepted['status'] == 'PASS_NATIVE_UPDATED_MODEL_FULL_TRAIN_TUNE_TEST'
        for row in accepted['rows']:
            pop = row['population']
            receipt = read(row['source']['path'])
            scores = np.load(receipt['result']['path'])
            assert scores.shape == base[pop].shape and abs(scores.mean() - row['ePDMS']) < 1e-9
            quality = base[pop].mean(1)
            difference = (scores - base[pop]).mean(1)
            masks = [quality < 70, (quality >= 70) & (quality <= 90), quality > 90]
            labels = ['原IL五噪声均分低于70', '原IL五噪声均分70至90（含90）', '原IL五噪声均分高于90']
            groups = [dict(group=label, scenes=int(mask.sum()),
                           mean_change=float(difference[mask].mean()),
                           contribution=float(difference[mask].sum() / len(difference)))
                      for label, mask in zip(labels, masks)]
            assert [g['scenes'] for g in groups] == populations[pop]['counts']
            assert abs(sum(g['contribution'] for g in groups) - row['delta_IL']) < 1e-9
            rows.append(dict(experiment=exp, population=pop, groups=groups,
                             source=row['source'], scores=receipt['result']))
    save(out, dict(status='PASS_NATIVE_GROUPS_ALIGNED_TO_FROZEN_CORE_THRESHOLDS',
        definition='Original IL Base five-noise mean: <70, [70,90], >90',
        populations=populations, rows=rows, Base_sources=sources,
        exact_original_core_group_source=core_source, validation_code=ref(__file__),
        original_native_ge90_diagnostic_receipts_retained=True,
        no_total_score_or_checkpoint_or_model_or_policy_changed=True,
        no_additional_training_or_generation=True))
    print('NATIVE_CORE_QUALITY_GROUPS_ALIGNED', populations, flush=True)


if __name__ == '__main__':
    main()
