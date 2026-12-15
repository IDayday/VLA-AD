"""Pair the BC-reference mixture with its identical trained heads executing directly on WOD."""

from anchor_explore import ROOT, TASK
from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, bind, extension, once, paired_intervals, read


MIXED = 'anchor-bc-mean-joint-a33'
DIRECT = 'anchor-bc-mean-pure-control'


def main():
    samples = OUT / 'extensions/dlc/features-complete.json'
    base = OUT / 'dlc/accepted.json'
    frozen = read(FREEZE)
    if read(samples)['freeze_sha256'] != bind(FREEZE)['sha256'] or len(frozen['targets']) != 479:
        raise ValueError('Wrong exact WOD replay fixture')
    actors = {}
    for name in (MIXED, DIRECT):
        home = HEADS / name / 'dlc'
        policy = TASK / 'runtime/edge-evening/policies' / name / 'policy.json'
        sealed = read(home.parent / 'freeze.json')
        score, rows = extension(home, name, base, samples)
        if set(rows) != set(frozen['targets']) or bind(policy) != sealed['weights']:
            raise ValueError('Different reference control or official WOD population')
        actors[name] = {'receipt': bind(home / 'accepted.json'), 'policy': bind(policy), 'config': read(policy),
                        'record': score, 'rows': rows}
    a, b = actors[MIXED], actors[DIRECT]
    if a['config']['reference_weights'] != b['config']['reference_weights'] or b['config']['mode'] != 'pure':
        raise ValueError('The direct baseline must execute the three exact same BC weights')
    labels = read(RUNTIME / 'labels.json')
    comparisons = {}
    for key in ('paired', 'complete_history_only'):
        frames = [tag for tag in frozen['targets'] if key == 'paired' or tag not in frozen['padding_targets']]
        cats = {}
        for tag in frames:
            cats.setdefault(labels[tag]['category'], []).append(tag)
        d = paired_intervals({'native-soft-mix': a['rows'], 'original': b['rows']}, cats, True)['original']
        aa, bb = a['record']['results'][key], b['record']['results'][key]
        comparisons[key] = {'frames': len(frames), 'sequences': len({k.rsplit('-', 1)[0] for k in frames}),
                            'mixed_RFS': aa['rfs_overall'], 'pure_BC_RFS': bb['rfs_overall'],
                            'mixed_minus_pure': d['main_minus_comparator'], 'ci95': d['ci95'],
                            'mixed_ADE4': aa['common_4s']['ade_4s_m'], 'pure_BC_ADE4': bb['common_4s']['ade_4s_m'],
                            'Spotlight': aa['spotlight_rfs']}
    proof = {'mixed': {k: a[k] for k in ('receipt', 'policy')}, 'pure': {k: b[k] for k in ('receipt', 'policy')},
             'reference_weights': a['config']['reference_weights'], 'paired': comparisons,
             'shared_feature_source': bind(samples), 'evaluator_revision': read(base)['score_revision'],
             'protocol': 'Four-second trajectories on the official five-second submission grid with shared terminal extrapolation'}
    once(ROOT / 'direct-control/WOD/accepted.json', proof)
    print(comparisons, flush=True)


if __name__ == '__main__':
    main()
