"""Read-only quality decomposition of every complete validation checkpoint."""
from native_common_v1 import *


def main():
    setup('native_curve_quality_diagnostics')
    import numpy as np
    import pandas as pd
    old = [pd.read_csv(IL / f'summary/TUNE/IL_BASE_S{j}.csv',
                       float_precision='round_trip').sort_values('index') for j in range(5)]
    indices = old[0]['index'].to_numpy()
    assert all(np.array_equal(f['index'].to_numpy(), indices) for f in old)
    baseline = 100 * np.asarray([f.score.to_numpy() for f in old]).T
    quality = baseline.mean(1)
    masks = [quality < 70, (quality >= 70) & (quality <= 90), quality > 90]
    labels = ['IL_Base_mean5_lt70', 'IL_Base_mean5_70_to90_inclusive', 'IL_Base_mean5_gt90']
    rows = []
    for exp in ['S219', 'S220', 'S221', 'S222', 'S223', 'S224', 'S221_S10', 'S222_H25']:
        pointer = ROOT / f'selection/{exp}/CURRENT_REVIEW.json'
        review_path = Path(read(pointer)['path']) if pointer.exists() else ROOT / f'selection/{exp}/CURVE_REVIEW_V1.json'
        review = read(review_path)
        assert review['status'] == 'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE'
        for point in review['curves']:
            receipt_path = Path(point['source']['path'])
            receipt = read(receipt_path)
            scores = np.load(receipt['result']['path'])
            assert scores.shape == baseline.shape and abs(scores.mean() - point['ePDMS']) < 1e-9
            difference = (scores - baseline).mean(1)
            group = [dict(group=label, scenes=int(mask.sum()),
                          baseline=float(baseline[mask].mean()),
                          updated=float(scores[mask].mean()),
                          delta=float(difference[mask].mean()),
                          contribution=float(difference[mask].sum() / len(indices)))
                     for label, mask in zip(labels, masks)]
            assert abs(sum(g['contribution'] for g in group) - difference.mean()) < 1e-9
            rows.append(dict(experiment=exp, segment=point['segment'],
                selected=point['segment'] == review['selected_segment'],
                mean_ePDMS=float(scores.mean()), delta_IL=float(difference.mean()),
                groups=group, zero_outcomes=int((scores == 0).sum()),
                five_noise_scene_score_std_mean=float(scores.std(1).mean()),
                source=ref(receipt_path)))
    save(ROOT / 'analysis/ALL_NATIVE_TUNE_CURVE_DIAGNOSTICS_V1.json', dict(
        status='PASS_ALL_NATIVE_FULL_TUNE_CHECKPOINT_QUALITY_DECOMPOSITIONS',
        population='TUNE', scenes=len(indices), noises=5, rows=rows,
        groups_fixed_by_original_IL_five_noise_mean=True,
        not_same_as_S0_training_hard_pool=True, no_TEST_read=True,
        no_new_recipe_or_checkpoint_selected=True))
    print('NATIVE_ALL_TUNE_CURVES_QUALITY_DECOMPOSED', len(rows), flush=True)


if __name__ == '__main__':
    main()
