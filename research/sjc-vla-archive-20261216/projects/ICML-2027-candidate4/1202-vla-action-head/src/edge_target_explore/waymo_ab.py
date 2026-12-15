"""Match the accepted exploratory NAVTEST identities to their fixed Waymo validation scores."""

import sys

from readout import RULES, TASK

sys.path.insert(0, str(TASK / 'src/edge_waymo'))
from common import FREEZE, OUT, RUNTIME, bind, once, read, sha
from score_validation import combine, paired_intervals


ARMS = ('joint-a50', 'v2-e80-a50', 'v1-e25-a33')
ROOT = TASK / 'runtime/edge-target-explore'
HEADS = OUT / 'extensions/heads'


def extension(path, expected, base, features=None):
    data = read(path / 'accepted.json')
    if (data['status'] != 'WOD_EXTENSION_PAIRED_ACCEPTED' or data['arm'] != expected
            or data['base_acceptance'] != bind(base) or data['row_scores'] != bind(path / 'row-scores.json')
            or data['protobuf'] != bind(path / 'validation.pb') or data['predictions'] != bind(path / 'predicted.json')):
        raise ValueError(f'Invalid official Waymo extension: {expected}')
    forecast = read(path / 'predicted.json')
    if features is not None and forecast['paired_feature_manifest'] != bind(features):
        raise ValueError('Different Waymo feature replay')
    return data, read(path / 'row-scores.json')['rfs']


def main():
    fen = read(FREEZE)
    base = OUT / 'dlc/accepted.json'
    base_data = read(base)
    if base_data['freeze_sha256'] != sha(FREEZE) or base_data['row_scores'] != bind(OUT / 'dlc/row-scores.json'):
        raise ValueError('The base Waymo pairing changed')
    feature_path = OUT / 'extensions/dlc/features-complete.json'
    features = read(feature_path)
    if (features['status'] != 'FEATURE_REPLAY_BITWISE_ACCEPTED' or features['freeze_sha256'] != sha(FREEZE)
            or set(features['frames']) != set(fen['targets']) or features['cards'] != 16):
        raise ValueError('The 16-PPU exact Waymo replay did not match the rating roster')
    base_rows = read(OUT / 'dlc/row-scores.json')['rfs']
    controls = {k: (base_data['results'], base_rows[k], bind(base)) for k in ('expert', 'expert-native-5s')}
    extra = {'drivor-mean': OUT / 'extensions-dsw-cpu/heads/drivor-mean/dlc',
             'compact-nominee': HEADS / 'compact-nominee/dlc',
             'local-same-epsilon-ungated': HEADS / 'local-same-epsilon-ungated/dlc'}
    for name, path in extra.items():
        data, rows = extension(path, name, base)
        controls[name] = data['results'], rows, bind(path / 'accepted.json')
    labels = read(RUNTIME / 'labels.json')
    ledgers = {protocol: read(ROOT / 'NAVTEST' / f'{protocol}-ledger.json') for protocol in ('v1', 'v2')}
    exposures = {}
    for name in ARMS:
        arm = 'target-' + name
        path = HEADS / arm / 'dlc'
        data, rows = extension(path, arm, base, feature_path)
        waymo_freeze = read(path.parent / 'freeze.json')
        hug_lock_path = ROOT / 'hug-locks' / arm / 'gate.json'
        hug_lock = read(hug_lock_path)
        policy = TASK / 'runtime/edge-evening/policies' / arm / 'policy.json'
        if (waymo_freeze['proof'] != bind(hug_lock_path) or waymo_freeze['weights'] != bind(policy)
                or hug_lock['policy'] != sha(policy) or read(policy)['rule'] != RULES[name]):
            raise ValueError('The Waymo and HUGSIM actors must have the same parameter and readout identity')
        nav_prediction = ROOT / 'NAVTEST' / f'{name}.json'
        navtest = {}
        for protocol, gate in hug_lock['role_eligible'].items():
            row = ledgers[protocol]['target_search'][name]
            if not row['eligible'] or row['value'] != gate['score'] or row['forecast_sha256'] != sha(nav_prediction):
                raise ValueError('Waymo result cannot be bound to the exact eligible NAVTEST prediction')
            navtest[protocol] = row
        if not navtest:
            raise ValueError('No qualified identity in NAVTEST')
        comparisons = {}
        for split, size in (('paired', 479), ('complete_history_only', 478)):
            keys = [key for key in fen['targets'] if split == 'paired' or key not in fen['padding_targets']]
            groups = {}
            for key in keys:
                groups.setdefault(labels[key]['category'], []).append(key)
            if len(keys) != size or len(groups) != 10 or len(rows) != 479:
                raise ValueError('Wrong Waymo rating-frame population or categories')
            score = data['results'][split]
            if score['spotlight_rfs'] is not None or abs(combine(rows, groups)['rfs_overall'] - score['rfs_overall']) > 1.e-10:
                raise ValueError('Waymo macro RFS was not reproduced')
            effects = {}
            for reference, (control, ref_rows, proof) in controls.items():
                if len(ref_rows) != 479 or set(rows) != set(ref_rows):
                    raise ValueError('All reference trajectories must match the rating-frame population')
                effect = paired_intervals({'native-soft-mix': rows, 'original': ref_rows}, groups, True)['original']
                score_ref = control[split].get('arms', {}).get(reference, control[split])['rfs_overall']
                effects[reference] = {'comparison_rfs_overall': score_ref, 'target_minus_comparator': effect['main_minus_comparator'],
                                      'ci95': effect['ci95'], 'control_receipt': proof}
            comparisons[split] = {'roster': {'frames': len(keys), 'sequences': len({k.rsplit('-', 1)[0] for k in keys})},
                                  'rfs_overall': score['rfs_overall'], 'spotlight_rfs': score['spotlight_rfs'],
                                  'rfs_by_category': score['category_rfs'], 'common_4s': score['common_4s'], 'comparisons': effects}
        exposures[name] = {'policy': bind(policy), 'native_prediction': bind(path / 'predicted.json'),
                           'native_protobuf': bind(path / 'validation.pb'), 'WOD_acceptance': bind(path / 'accepted.json'),
                           'NAVTEST': navtest, 'subsets': comparisons}
    to = ROOT / 'WOD/accepted.json'
    once(to, {'selection': 'Frozen HUG panel and NAVTEST exploration identities. No selection, fitting, or tuning used Waymo ratings.',
              'waymo_revision': base_data['score_revision'], 'base_acceptance': bind(base),
              'identical_features': bind(feature_path), 'coverage': {k: base_data['results']['paired'][k] for k in ('frames', 'sequences', 'category_counts')},
              'five_second_protocol': 'Official RFS from the 20-point 4 Hz grid using interpolation and terminal 0.5-second XY velocity for the last 1 second; expert-native-5s retains direct native horizon.',
              'bootstrap_unit': 'Scene clustered within rating category', 'strategies': exposures})
    print({name: a['subsets']['paired']['rfs_overall'] for name, a in exposures.items()}, flush=True)


if __name__ == '__main__':
    main()
