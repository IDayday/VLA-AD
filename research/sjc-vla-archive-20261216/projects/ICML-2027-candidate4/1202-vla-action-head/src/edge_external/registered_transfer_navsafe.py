"""Attach the NAVTEST-qualified adaptive GTRS or joint-a50 actor to the exact NavSafe roster."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import gtrs_teacher_navsafe as native
from actor_extension import resolve_file
from gtrs_teacher_source import utc
from interleave_campaigns import NAV_SRC
from navsafe_runner import write
from policy import DELIVERY, HERE, RUNTIME, TASK, read, sha
from promote_navsafe_balanced import task_file
from submit_campaign import SECOND_DLC, submit

STUDENTS = RUNTIME / 'gtrs-teacher/matched-students'
PRIMARY = STUDENTS / 'official/TEST/B-decision.json'
ALTERNATE = STUDENTS / 'v2-readout-selection/official/TEST/B-decision.json'
JOINT = 'target-joint-a50'
ROOT = RUNTIME / 'navsafe/registered-transfer'
ADAPTER = ('registered_transfer_navsafe.py', 'registered_transfer_navsafe.sh', 'registered_transfer_navsafe_scene.py',
           'actor_extension.py', 'local_c4_entry.py', 'gtrs_teacher_navsafe.py')


def immutable(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f'Frozen transfer artifact changed {path}')
    if not path.exists():
        write(path, data)


def prereq(arm, *, engineering=False):
    alternate = read(ALTERNATE) if ALTERNATE.exists() else None
    if arm != JOINT or not engineering:
        primary = read(PRIMARY)
        score = primary['scores'][primary['candidate']]
        if primary['qualifies'] or score >= 92:
            raise ValueError('The first qualified GTRS arm already owns the formal NavSafe slot')
        if score >= 91.5 and not alternate:
            raise ValueError('Allow the bounded full-v2 GTRS readout search to finish first')
    if arm != JOINT:
        if not alternate or not alternate['qualifies'] or alternate['nominee'] != arm or alternate['rows'] != 12146:
            raise ValueError('Select the same frozen full NAVTEST v2-qualified GTRS alternative')
        config = Path(alternate['policy'])
        if alternate['policy_sha256'] != sha(config) or alternate['native'] != sha(ALTERNATE.with_name('v2-verified.json')):
            raise ValueError('Changed v2-approved frozen policy')
        core = TASK / read(config)['original_policy']
        if sha(core) != read(config)['original_sha256']:
            raise ValueError('Changed trained G2 reference')
        deps = [PRIMARY, ALTERNATE, ALTERNATE.with_name('v2-verified.json'), core, HERE / 'gtrs_teacher_actor.py']
        return config, HERE / 'gtrs_teacher_adaptive_actor.py', deps, {'v2': alternate['value']}
    if alternate and alternate['qualifies'] and not engineering:
        raise ValueError('The selected GTRS alternative has NavSafe priority')
    entry_path = TASK / 'runtime/edge-evening/policies' / arm / 'hug-entry.json'
    entry = read(entry_path)
    if entry['method'] != arm or entry['kind'] != 'custom':
        raise ValueError('Different HUG actor was recorded')
    config = resolve_file({'path': entry['weights'], 'sha256': entry['weights_sha256']})
    plugin = resolve_file({'path': entry['plugin'], 'sha256': entry['plugin_sha256']})
    cfg = read(config)
    if cfg['rule'] != {'alpha': .5, 'column': 'joint', 'epsilon': .008}:
        raise ValueError('Preserve the exact joint-a50 scoring weights, threshold, and interpolation')
    deps = [entry_path, *(resolve_file(ref) for ref in cfg['dependencies'].values())]
    values = {}
    for v in ('v1', 'v2'):
        path = TASK / 'runtime/edge-target-explore/NAVTEST' / v / 'complete.json'
        report = read(path)
        row = report['predictions']['joint-a50']
        forecast = Path(row['file'])
        if not forecast.is_absolute():
            forecast = TASK / forecast
        if not report['full_split_covered'] or report['scenes'] != 12146 or sha(forecast) != row['sha256']:
            raise ValueError('Require the exact fully scored joint-a50 command archive')
        values[v] = report['models']['joint-a50']['value']
        deps.extend((path, forecast))
    if values['v1'] < 94 or values['v2'] < 92:
        raise ValueError('Unexpected loss of the complete joint-a50 NAVSIM identity')
    return config, plugin, deps, values


def setup(arm):
    from navsafe_balanced import FORECAST

    home = ROOT / arm
    home.mkdir(exist_ok=True, parents=True)
    config, plugin, deps, native_values = prereq(arm, engineering=True)
    path = home / 'B-eligible.json'
    registered = read(path)['registered_utc'] if path.exists() else utc()
    immutable(path, {'arm': arm, 'navtest_scores': native_values, 'registered_utc': registered,
                     'source_receipts': [native.local.reference(p) for p in deps]})
    backbone = read(DELIVERY / 'manifest.json')['frozen_g2_checkpoint_sha256']
    immutable(home / 'actor.json', {'backbone_sha256': backbone, 'arms': {arm: {
              'plugin': native.local.reference(plugin), 'checkpoint': native.local.reference(config),
              'dependencies': [native.local.reference(p) for p in (*deps, path)]}},
              'registration': 'Uses only the same fully authenticated NAVTEST and native actor configuration.'})
    old = read(native.ROOT / 'freeze.json')
    immutable(home / 'freeze.json', {**old, 'frozen_weights': native.identities()})
    immutable(home / 'schedule.json', {**read(FORECAST), 'phase_freeze_sha256': sha(home / 'freeze.json')})


def run(args):
    class Launch:
        STDOUT = subprocess.STDOUT

        @staticmethod
        def run(command, **kwargs):
            if Path(command[0]) != HERE / 'gtrs_teacher_navsafe.sh':
                raise ValueError('Unexpected fixed real renderer launcher')
            return subprocess.run([HERE / 'registered_transfer_navsafe.sh', *command[1:]], **kwargs)

    with patch.object(native, 'subprocess', Launch):
        native.run(args)


def stage(arm):
    prereq(arm)
    home = ROOT / arm
    smoke = read(home / 'dsw-v1/matched-input-dsw.json')
    if smoke['actor'] != sha(home / 'actor.json') or not smoke['verified_after_handoff']:
        raise ValueError('Need the matched real DSW rollout before the 16-device gate')
    sources = [HERE / name for name in dict.fromkeys((*NAV_SRC, *ADAPTER, 'gtrs_teacher_source.py',
               'gtrs_teacher_actor.py', 'gtrs_teacher_adaptive_actor.py', 'navsafe_hard_reference.py', 'navsafe_expert_comparison.py'))]
    entry = ['env', f'C4_REGISTERED_NAVSAFE_ARM={arm}', '{python}', '-B', 'src/edge_external/registered_transfer_navsafe.py']
    prefix = f'c4-e4-navsafe-transfer-{arm}'
    tasks = {}

    def add(label, argv, deps, required=(), gpu=16):
        name = f'{prefix}-{label}'
        path = task_file(name)
        if not path.is_file():
            submit(name, [*entry, *argv], sources, gpus=gpu, priority=-15 if gpu else -21, deps=deps,
                   gates=(home / 'B-eligible.json', home / 'freeze.json', home / 'schedule.json', *required), job=SECOND_DLC)
        tasks[name] = sha(path)
        return name

    gate = add('gate-v1', ['gate', native.CASES[0], '--arms', arm], ['c4-e4-ungated-navsafe-full-native-v1'],
               [home / 'dsw-v1/matched-input-dsw.json'])
    verified = add('matched-gate-v1', ['aggregate', 'gate'], [gate], gpu=0)
    shards = [add(f'balanced-{i:02}-v1', ['balanced', batch, '--shard', str(i)], [verified],
                  [home / 'matched-gate/complete.json']) for i, batch in enumerate(native.CASES[1:])]
    add('matched-full-v1', ['aggregate', 'full'], shards, gpu=0)
    write(home / 'queue.json', {'arm': arm, 'cohort': 280, 'tasks': tasks, 'source': sha(home / 'B-eligible.json'),
                               'source_priority_decisions': {str(p): sha(p) for p in (PRIMARY, ALTERNATE) if p.exists()},
                               'result': str(home / 'matched-full/complete.json')})


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    arm = os.environ['C4_REGISTERED_NAVSAFE_ARM']
    if arm != JOINT and arm not in ('gtrs-joint-a20', 'gtrs-joint-a50', 'gtrs-v2-a33'):
        raise ValueError('Unknown NAVTEST-qualified transfer arm')
    home = ROOT / arm
    with patch.multiple(native, ARM=arm, ARMS=(arm,), NAV=home, NATIVE=home, LOCK=home / 'actor.json', ADAPTER=ADAPTER):
        if action == 'setup':
            setup(arm)
        elif action == 'actor':
            with patch.multiple(native.local, LOCK=native.LOCK, ARMS=native.ARMS):
                native.local.actor('navsafe', args)
        elif action == 'smoke-proof':
            native.check_smoke()
        elif action == 'stage':
            stage(arm)
        elif action == 'aggregate':
            native.aggregate(args[0])
        else:
            run([action, *args])
