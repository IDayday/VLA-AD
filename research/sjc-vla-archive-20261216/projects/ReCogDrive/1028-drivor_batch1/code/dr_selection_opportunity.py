"""Descriptive reuse of accepted results; no inference, fitting, or selection."""
from dr_common import ROOT, read, ref, atomic, stamp


def main():
    import numpy as np

    previous = read(ROOT / 'analysis/COMPLETE.json')
    truth = np.load(ROOT / 'analysis/COMPONENTS.npy', mmap_mode='r')
    proxy = np.load(ROOT / 'runs/FORMAL/PROXY.npy', mmap_mode='r')
    results = {}
    for population in ('FULL_TRAIN', 'TEST'):
        with np.load(ROOT / 'analysis' / f'{population}_MATRIX.npz') as data:
            indices, selected = data['indices'], data['selected']
        score = truth[:, :, 0][indices] * 100
        order = np.argsort(-proxy[indices], axis=1, kind='stable')
        assert np.array_equal(order[:, 0], selected)
        ranked = np.take_along_axis(score, order, axis=1)
        best, actual = score.max(1), ranked[:, 0]
        regret = best - actual
        assert np.isfinite(score).all() and (regret >= 0).all()
        assert abs(actual.mean() - previous['populations'][population]['actual_PDMS']) < 1e-10
        groups = {}
        for threshold in (70, 90, 95):
            mask = actual < threshold
            groups[str(threshold)] = {
                'count': int(mask.sum()),
                'fraction_below': float(mask.mean()),
                'mean_regret': float(regret[mask].mean()) if mask.any() else None,
                'share_of_total_regret': float(regret[mask].sum() / regret.sum()),
                'contribution_to_overall_regret': float(regret[mask].sum() / len(indices)),
            }
        results[population] = {
            'scenes': len(indices),
            'actual_PDMS': float(actual.mean()),
            'oracle_PDMS': float(best.mean()),
            'uniform_candidate_PDMS': float(score.mean()),
            'oracle_ceiling_gap_to_100': float(100 - best.mean()),
            'selection_regret': float(regret.mean()),
            'oracle_at_least_fraction': {str(t): float((best >= t).mean()) for t in (90, 95, 99, 99.9, 100)},
            'selected_quality_groups': groups,
            'predicted_topk': {
                str(k): {
                    'candidate_mean_PDMS': float(ranked[:, :k].mean()),
                    'oracle_inside_topk_PDMS': float(ranked[:, :k].max(1).mean()),
                    'fraction_with_candidate_above90': float((ranked[:, :k] > 90).any(1).mean()),
                } for k in (1, 2, 4, 8, 16, 32, 64)
            },
            'largest_regret_scenes_share_of_total': {
                str(percent): float(np.sort(regret)[-int(np.ceil(len(indices) * percent / 100)):].sum() / regret.sum())
                for percent in (1, 5, 10, 20)
            },
        }
    output = ROOT / 'analysis/selection_opportunity_20261028/RESULT.json'
    atomic(output, {
        'time': stamp(),
        'purpose': '现有结果的讨论性汇总，不执行新推理、不拟合修复方法、不据此选择测试配置。',
        'limits': 'Top-k 是原完整64候选联合打分后的排名；其中Oracle不等于可部署结果，也不等于修改候选后重评分结果。',
        'source': ref(__file__),
        'accepted_analysis': ref(ROOT / 'analysis/COMPLETE.json'),
        'populations': results,
    }, exclusive=True)
    print(output)


if __name__ == '__main__':
    main()
