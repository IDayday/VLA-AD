"""Evaluate an eligible source-trained G2 actor on the original real NavSafe PPU roster."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import local_c4_entry as local
from actor_extension import resolve_file
from policy import DELIVERY, HERE, RUNTIME, TASK, read, sha
from ungated_entry import NAV as PRIOR_NAV


ARM = 'source-reference-gtrs-ungated'
ARMS = (ARM,)
FORMAL = RUNTIME / 'gtrs-teacher/matched-students'
NATIVE = FORMAL / 'official/TEST'
ROOT = RUNTIME / 'navsafe'
NAV = ROOT / 'source-reference-gtrs'
LOCK = NAV / 'actor.json'
CASES = ('paired-gate-v1', *(f'balanced-shard-{i:02}-v1' for i in range(4)))
CONFIG = FORMAL / 'policies' / ARM / 'policy.json'
ADAPTER = ('gtrs_teacher_navsafe.py', 'gtrs_teacher_navsafe.sh', 'gtrs_teacher_navsafe_scene.py', 'local_c4_entry.py', 'actor_extension.py')


def identities():
    document = read(LOCK)
    arm = document['arms'][ARM]
    for reference in (arm['plugin'], arm['checkpoint'], *arm['dependencies']):
        resolve_file(reference)
    return {'manifest_sha256': sha(LOCK), 'model': document, 'adapter_sha256': {name: sha(HERE / name) for name in ADAPTER}}


def setup():
    from navsafe_balanced import FORECAST
    from navsafe_runner import write

    qualifies = read(NATIVE / 'B-eligible.json')
    frozen = read(FORMAL / 'frozen-policy.json')
    if ((qualifies['qualifies'], qualifies['rows'], qualifies['candidate']) != (True, 12146, ARM)
            or qualifies['scores'][ARM] < 92 or frozen['policies'][ARM] != sha(CONFIG)
            or qualifies['frozen'] != sha(FORMAL / 'frozen-policy.json')
            or qualifies['native'] != sha(NATIVE / 'v2-verified.json')):
        raise ValueError('NavSafe requires the unchanged full-v2-qualified B readout')
    weights = read(CONFIG)
    backbone = read(DELIVERY / 'manifest.json')['frozen_g2_checkpoint_sha256']
    if frozen['backbone_sha256'] != backbone:
        raise ValueError('The NAVTEST and online simulator backbones differ')
    dependencies = {name: digest for name, digest in weights['dependencies'].items()}
    dependencies[weights['weight']] = weights['weight_sha256']
    assets = [{'path': str(TASK / name), 'sha256': digest} for name, digest in dependencies.items()]
    assets.extend(local.reference(item) for item in (NATIVE / 'B-eligible.json', NATIVE / 'v2-verified.json', FORMAL / 'frozen-policy.json'))
    NAV.mkdir(parents=True, exist_ok=True)

    def immutable(path, data):
        if path.exists() and read(path) != data:
            raise ValueError(f'Cannot modify frozen NavSafe input: {path}')
        if not path.exists():
            write(path, data)

    immutable(LOCK, {'backbone_sha256': backbone, 'arms': {ARM: {'plugin': local.reference(HERE / 'gtrs_teacher_actor.py'),
        'checkpoint': local.reference(CONFIG), 'dependencies': assets}}, 'native_v2': qualifies['scores'][ARM],
        'registration': 'Source training selected after earlier closed-loop results; same NAVTEST v2 actor used unchanged.'})
    original = read(ROOT / 'freeze.json')
    immutable(NAV / 'freeze.json', {**original, 'frozen_weights': identities()})
    immutable(NAV / 'schedule.json', {**read(FORECAST), 'phase_freeze_sha256': sha(NAV / 'freeze.json')})


def run(args):
    import navsafe_balanced as balanced
    import navsafe_runner as runner

    def launch(command, **kwargs):
        if Path(command[0]) != HERE / 'navsafe.sh':
            raise ValueError('Unexpected renderer scene entry')
        kwargs['timeout'] = 5400
        return subprocess.run([HERE / 'gtrs_teacher_navsafe.sh', *command[1:]], **kwargs)

    runner.ROOT, runner.ARMS, runner.weights = NAV, ARMS, identities
    runner.subprocess = SimpleNamespace(run=launch, STDOUT=subprocess.STDOUT)
    if args[0] == 'balanced':
        parser = argparse.ArgumentParser()
        parser.add_argument('output')
        parser.add_argument('--shard', required=True, type=int, choices=range(4))
        opts = parser.parse_args(args[1:])
        opts.shards, opts.arms = 4, list(ARMS)
        balanced.ROOT, balanced.FORECAST, balanced.weights = NAV, NAV / 'schedule.json', identities
        balanced.launch(opts)
    else:
        sys.argv[1:] = args
        runner.main()


def check_smoke():
    from navsafe_runner import actions, write
    from submit_campaign import BASELINE

    new = NAV / 'dsw-v1'
    proof = read(new / 'accepted.json')
    if len(proof['scenes']) != 1 or proof['arms'] != [ARM] or proof['mode'] != 'engineering' or proof['freeze_sha256'] != sha(NAV / 'freeze.json'):
        raise ValueError('DSW must use the identical original engineering scene')
    token, = proof['scenes']
    event = read(new / 'episodes' / token / ARM / 'accepted.json')
    observed = actions(Path(event['run']), True)
    prior = read(ROOT / 'paired-gate-v1/episodes' / token / BASELINE[1] / 'accepted.json')['observed']
    if observed != event['observed'] or observed['decisions'] < 4 or len(observed['first']) != 3:
        raise ValueError('Native DSW action proof did not reproduce')
    if observed['first'] != prior['first']:
        raise ValueError('Changed initial camera images or vehicle state')
    write(new / 'matched-input-dsw.json', {'scene': token, 'actor': sha(LOCK), 'verified_after_handoff': True,
                                          'native_own': observed, 'native_reference_initial': prior['first']})


def aggregate(scope):
    from navsafe_expert_comparison import ARMS as LOCAL_ARMS, EXPERT_NAMES, LOCAL, LOCAL_NAMES, verify
    from navsafe_hard_reference import OLD_NAMES
    from navsafe_runner import write
    from submit_campaign import BASELINE
    from ungated_entry import ARM as PRIOR_ARM

    original = read(ROOT / 'freeze.json')
    selected = set(original['gate_tokens'] if scope == 'gate' else [r['token'] for r in original['rows']])
    original_physics = {k: v for k, v in original.items() if k != 'frozen_weights'}
    series = ((NAV, CASES, ARMS), (ROOT, OLD_NAMES, BASELINE), (LOCAL, LOCAL_NAMES, LOCAL_ARMS),
              (ROOT, EXPERT_NAMES, ('expert',)), (PRIOR_NAV, CASES, (PRIOR_ARM,)))
    all_arms = tuple(arm for _, _, names in series for arm in names)
    by_token = {token: {} for token in sorted(selected)}
    for root, labels, names in series:
        if {k: v for k, v in read(root / 'freeze.json').items() if k != 'frozen_weights'} != original_physics:
            raise ValueError(f'Native renderer or controller freeze changed: {root}')
        values = verify(root, labels[:1] if scope == 'gate' else labels, names)
        if values.keys() != selected:
            raise ValueError(f'Incomplete original scene roster {root}')
        for token, row in values.items():
            by_token[token].update(row)
    rec = {row['token']: row['source_recording'] for row in original['rows']}
    for token, rows in by_token.items():
        if any(row['observed']['first'] != rows[ARM]['observed']['first'] for row in rows.values()):
            raise ValueError(f'Native initial handoff changed at {token}')
    result = {}
    for control in all_arms[1:]:
        cases = [token for token, row in by_token.items() if row[ARM]['state'] == row[control]['state'] == 'SCORED']
        delta = np.array([by_token[t][ARM]['score'] - by_token[t][control]['score'] for t in cases])
        result[control] = {'matched_scored': len(cases), 'mean_delta': float(delta.mean()),
                           'win_loss_tie': [int((delta > 0).sum()), int((delta < 0).sum()), int((delta == 0).sum())]}
        if scope == 'full':
            names, slots = np.unique([rec[t] for t in cases], return_inverse=True)
            draw = np.random.default_rng(271011).multinomial(len(names), np.full(len(names), 1/len(names)), size=10000)
            sample = draw @ np.bincount(slots, weights=delta) / (draw @ np.bincount(slots))
            result[control]['ci95_source_recordings'] = np.quantile(sample, [.025, .975]).tolist()
    dest = NAV / f'matched-{scope}'
    dest.mkdir(exist_ok=True)
    with (dest / 'paired-scenes.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['scene', 'source_recording', *all_arms])
        writer.writerows([token, rec[token], *(rows[arm]['score'] for arm in all_arms)] for token, rows in by_token.items())
    primary = [r[ARM] for r in by_token.values()]
    subset = [r['score'] for r in primary if r['state'] == 'SCORED']
    write(dest / 'complete.json', {'scope': scope, 'scenes': len(selected), 'scored': len(subset), 'main': ARM,
           'ds': float(np.mean(subset)), 'native_successes': sum(r['success'] for r in primary),
           'termination': dict(Counter(r['reason'] for r in primary)), 'same_scene': result,
           'v2_eligible': sha(NATIVE / 'B-eligible.json'), 'phase_freeze': sha(NAV / 'freeze.json'),
           'csv': sha(dest / 'paired-scenes.csv')})


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'setup':
        setup()
    elif command == 'smoke-proof':
        check_smoke()
    elif command == 'aggregate':
        aggregate(args[0])
    elif command == 'actor':
        with patch.multiple(local, LOCK=LOCK, ARMS=ARMS):
            local.actor('navsafe', args)
    else:
        run([command, *args])
