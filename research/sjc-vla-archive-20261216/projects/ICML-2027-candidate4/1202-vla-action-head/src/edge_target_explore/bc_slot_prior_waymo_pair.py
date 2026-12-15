"""Pair fixed slot priors with the learned and previously permuted Waymo heads."""

from collections import defaultdict

from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, TASK, bind, extension, once, paired_intervals, read


ROOT = TASK / 'runtime/edge-target-explore/bc-fixed-slot-prior'
REFERENCE = ('anchor-bc-mean-joint-a33', 'bc-score-permuted-s271581', 'bc-score-permuted-s271582', 'bc-score-permuted-s271583')


def main():
    geometry = ROOT / 'WOD/geometry.json'
    trial = read(geometry)
    base = OUT / 'dlc/accepted.json'
    features = OUT / 'extensions/dlc/features-complete.json'
    finished = {name: extension(HEADS / name / 'dlc', name, base, features)
                for name in (*trial['geometry'], *REFERENCE)}
    freeze = read(FREEZE)
    labels = read(RUNTIME / 'labels.json')
    result = {}
    for scope in ('paired', 'complete_history_only'):
        keys = [key for key in freeze['targets'] if scope == 'paired' or key not in freeze['padding_targets']]
        groups = defaultdict(list)
        for key in keys:
            groups[labels[key]['category']].append(key)
        scores = {name: val[0]['results'][scope]['rfs_overall'] for name, val in finished.items()}
        paired = {}
        for arm in trial['geometry']:
            paired[arm] = {}
            for other in REFERENCE:
                data = {'native-soft-mix': finished[arm][1], 'original': finished[other][1]}
                effect = paired_intervals(data, groups, True)['original']
                paired[arm][other] = {'fixed_minus_reference': effect['main_minus_comparator'], 'ci95': effect['ci95']}
        result[scope] = {'RFS': scores, 'pairs': paired, 'frames': len(keys),
                         'scenes': len({k.rsplit('-', 1)[0] for k in keys}), 'Spotlight': None}
    references = {name: bind(HEADS / name / 'dlc/accepted.json') for name in finished}
    once(ROOT / 'WOD/accepted.json', {'geometry': bind(geometry), 'input_features': bind(features),
         'native': references, 'populations': result})
    print(result, flush=True)


if __name__ == '__main__':
    main()
