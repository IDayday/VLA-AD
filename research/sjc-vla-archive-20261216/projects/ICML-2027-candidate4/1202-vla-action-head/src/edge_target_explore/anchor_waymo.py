"""Bind the nominated BC-anchor Waymo scores to the same full native NAVTEST policy."""

from anchor_explore import ROOT, TASK
from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, bind, combine, extension, once, paired_intervals, read, sha


def main():
    strategy = read(ROOT / 'hug-panel-acceptance.json')['full_nomination']
    if strategy != 'bc-mean-joint-a33':
        raise ValueError('Expected the single registered BC-anchor full candidate')
    arm = 'anchor-' + strategy
    p = HEADS / arm / 'dlc'
    base_path = OUT / 'dlc/accepted.json'
    feature_path = OUT / 'extensions/dlc/features-complete.json'
    base = read(base_path)
    w, rows = extension(p, arm, base_path, feature_path)
    feature_info = read(feature_path)
    original = read(FREEZE)
    if (feature_info['cards'] != 16 or feature_info['status'] != 'FEATURE_REPLAY_BITWISE_ACCEPTED'
            or feature_info['freeze_sha256'] != sha(FREEZE) or base['freeze_sha256'] != sha(FREEZE)
            or set(feature_info['frames']) != set(original['targets']) or len(rows) != 479):
        raise ValueError('Wrong exact feature or score population')
    policy = TASK / 'runtime/edge-evening/policies' / arm / 'policy.json'
    actor = read(p.parent / 'freeze.json')
    proof = ROOT / 'hug-proofs' / (strategy + '.json')
    verified = read(proof)
    predictions = ROOT / 'NAVTEST' / (strategy + '.json')
    if actor['weights'] != bind(policy) or actor['proof'] != bind(proof) or verified['forecast'] != sha(predictions):
        raise ValueError('Waymo and NAVTEST do not share their exact causal action identity')
    controls = {}
    reference = read(OUT / 'dlc/row-scores.json')['rfs']
    for k in ('expert', 'expert-native-5s'):
        controls[k] = (reference[k], base['results'], bind(base_path))
    for k, path in {'direct-drivor': OUT / 'extensions-dsw-cpu/heads/drivor-mean/dlc',
                    'stage-B-v2-e80-a50': HEADS / 'target-v2-e80-a50/dlc',
                    'local-same-epsilon-ungated': HEADS / 'local-same-epsilon-ungated/dlc'}.items():
        true_arm = {'direct-drivor': 'drivor-mean', 'stage-B-v2-e80-a50': 'target-v2-e80-a50'}.get(k, k)
        meta, raw = extension(path, true_arm, base_path)
        controls[k] = (raw, meta['results'], bind(path / 'accepted.json'))
    labels = read(RUNTIME / 'labels.json')
    paired = {}
    for scope, count in (('paired', 479), ('complete_history_only', 478)):
        keys = [key for key in original['targets'] if scope == 'paired' or key not in original['padding_targets']]
        groups = {}
        for key in keys:
            groups.setdefault(labels[key]['category'], []).append(key)
        score = w['results'][scope]
        if (len(keys) != count or len(groups) != 10 or score['spotlight_rfs'] is not None
                or abs(combine(rows, groups)['rfs_overall'] - score['rfs_overall']) > 1.e-10):
            raise ValueError('Official adapted macro-average changed')
        comparison = {}
        for name, (ref, report, origin) in controls.items():
            if set(ref) != set(rows):
                raise ValueError('Reference Waymo rated frames do not match')
            how = paired_intervals({'native-soft-mix': rows, 'original': ref}, groups, True)['original']
            val = report[scope].get('arms', {}).get(name, report[scope])['rfs_overall']
            comparison[name] = {'reference_RFS': val, 'difference': how['main_minus_comparator'],
                                'ci95': how['ci95'], 'reference_WOD': origin}
        paired[scope] = {'frames': len(keys), 'scenes': len({key.rsplit('-', 1)[0] for key in keys}),
                         'RFS': score['rfs_overall'], 'Spotlight': None, 'ADE4_m': score['common_4s']['ade_4s_m'],
                         'categories': score['category_rfs'], 'comparisons': comparison}
    once(ROOT / 'WOD/accepted.json', {'strategy': strategy, 'policy': bind(policy), 'feature_replay': bind(feature_path),
                                     'native_acceptance': bind(p / 'accepted.json'), 'WOD_protobuf': w['protobuf'],
                                     'official_scorer': base['score_revision'], 'NAVTEST': verified['authority'],
                                     'NAVTEST_forecast': bind(predictions), 'paired': paired,
                                     'status': 'Full fixed Waymo validation. Waymo ratings were never used to select the strategy.'})
    print(strategy, paired['paired']['RFS'], paired['paired']['comparisons'], flush=True)


if __name__ == '__main__':
    main()
