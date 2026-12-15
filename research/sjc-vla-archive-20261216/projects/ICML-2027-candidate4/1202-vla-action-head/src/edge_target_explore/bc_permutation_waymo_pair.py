"""Pair exact scored Waymo forecasts without changing the native evaluator environment."""

from collections import defaultdict

from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, TASK, bind, extension, once, paired_intervals, read


ROOT = TASK / 'runtime/edge-target-explore/bc-score-permutation'
ORIGINAL = 'anchor-bc-mean-joint-a33'


def main():
    overview = read(ROOT / 'WOD/geometry.json')
    main = OUT / 'dlc/accepted.json'
    feature_file = OUT / 'extensions/dlc/features-complete.json'
    compare = {name: extension(HEADS / name / 'dlc', name, main, feature_file) for name in overview['geometry']}
    past, past_rows = extension(HEADS / ORIGINAL / 'dlc', ORIGINAL, main, feature_file)
    registration = read(FREEZE)
    labels = read(RUNTIME / 'labels.json')
    result = {}
    for population in ('paired', 'complete_history_only'):
        chosen = [key for key in registration['targets'] if population == 'paired' or key not in registration['padding_targets']]
        cats = defaultdict(list)
        for key in chosen:
            cats[labels[key]['category']].append(key)
        indicator = {}
        for name, (report, row) in compare.items():
            pair = paired_intervals({'native-soft-mix': past_rows, 'original': row}, cats, True)['original']
            indicator[name] = {'RFS': report['results'][population]['rfs_overall'], 'learned_minus_permuted': pair['main_minus_comparator'],
                               'ci95': pair['ci95']}
        result[population] = {'frames': len(chosen), 'scenes': len({key.rsplit('-', 1)[0] for key in chosen}),
                              'original_RFS': past['results'][population]['rfs_overall'], 'variants': indicator}
    once(ROOT / 'WOD/accepted.json', {'frozen': bind(ROOT / 'frozen.json'), 'same_causal_features': bind(feature_file),
         'original': bind(HEADS / ORIGINAL / 'dlc/accepted.json'), 'Spotlight': None,
         'comparisons': result, 'geometry': bind(ROOT / 'WOD/geometry.json')})
    print(result, flush=True)


if __name__ == '__main__':
    main()
