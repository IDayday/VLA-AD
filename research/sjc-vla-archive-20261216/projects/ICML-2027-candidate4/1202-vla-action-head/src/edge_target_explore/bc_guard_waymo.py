"""Verify matched Waymo scoring and coverage of the frozen source support gate."""

from readout import TASK
from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, bind, extension, once, paired_intervals, read


NAME = 'bc-mean-source-guard'
PURE = 'bc-mean-pure'
ROOT = TASK / 'runtime/edge-target-explore/bc-source-guard'


def main():
    sources = {'guard': NAME, 'mixture': 'anchor-bc-mean-joint-a33', 'direct': 'anchor-bc-mean-pure-control'}
    features = OUT / 'extensions/dlc/features-complete.json'
    base = OUT / 'dlc/accepted.json'
    rules = read(ROOT / 'WOD/routing.json')
    frozen = read(FREEZE)
    if (rules['feature']['sha256'] != bind(features)['sha256'] or set(rules['routes']) != set(frozen['targets'])
            or len(rules['routes']) != 479 or read(features)['cards'] != 16):
        raise ValueError('Changed admitted Waymo feature population')
    policies = {}
    for name, arm in sources.items():
        folder = HEADS / arm / 'dlc'
        proof, episodes = extension(folder, arm, base, features)
        if set(episodes) != set(frozen['targets']):
            raise ValueError('Not the same official rated Waymo frames')
        policies[name] = (proof['results'], episodes, bind(folder / 'accepted.json'))
    paired = {}
    labels = read(RUNTIME / 'labels.json')
    for scope, count in (('paired', 479), ('complete_history_only', 478)):
        keys = [f for f in frozen['targets'] if scope == 'paired' or f not in frozen['padding_targets']]
        cats = {}
        for f in keys:
            cats.setdefault(labels[f]['category'], []).append(f)
        if len(keys) != count or len(cats) != 10:
            raise ValueError('Incorrect rating roster')
        guard = policies['guard'][1]
        different = {}
        for name in ('mixture', 'direct'):
            res = paired_intervals({'native-soft-mix': guard, 'original': policies[name][1]}, cats, True)['original']
            different[name] = {'difference': res['main_minus_comparator'], 'ci95': res['ci95']}
        paired[scope] = {'frames': count, 'scenes': len({f.rsplit('-', 1)[0] for f in keys}),
                         'RFS': {k: v[0][scope]['rfs_overall'] for k, v in policies.items()},
                         'ADE4': {k: v[0][scope]['common_4s']['ade_4s_m'] for k, v in policies.items()},
                         'outside': sum(rules['routes'][f]['executed'] == PURE for f in keys),
                         'coverage_by_category': {k: {'n': len(v), 'pure_fallback': sum(rules['routes'][f]['executed'] == PURE for f in v)}
                                                  for k, v in cats.items()},
                         'paired_differences': different}
    document = {'calibration': bind(ROOT / 'freeze.json'), 'official_rating': read(base)['score_revision'],
                'candidates': {k: v[2] for k, v in policies.items()}, 'trigger': bind(ROOT / 'WOD/routing.json'),
                'source': bind(features), 'shared_4s_to_5s': True, 'Spotlight': None, 'matched': paired}
    once(ROOT / 'WOD/accepted.json', document)
    print(paired['paired'], flush=True)


if __name__ == '__main__':
    main()
