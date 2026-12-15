"""Run a bounded NAVTEST v2 readout selection only after the first GTRS result."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from gtrs_teacher_adaptive_actor import AdaptiveReadout, READOUT, RULES
from gtrs_teacher_native import CONFIGS, NAMES, SOURCE
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from gtrs_teacher_training import FORMAL

OUTPUT = FORMAL / 'v2-readout-selection'
V2 = OUTPUT / 'official/TEST'
POLICIES = {k: OUTPUT / 'policies' / k / 'policy.json' for k in RULES}
ACTOR = Path(__file__).with_name('gtrs_teacher_adaptive_actor.py')


def setup():
    old_primary = SOURCE / 'B-decision.json'
    primary = read(old_primary)
    score = primary['scores'][NAMES['gtrs']]
    if primary['qualifies'] or not 91.5 <= score < 92:
        raise ValueError('Bounded post-NAVTEST selection requires the first GTRS arm to miss v2 by at most 0.5 points')
    source = CONFIGS[NAMES['gtrs']]
    verify(FORMAL / 'frozen-policy.json', primary['frozen'])
    verify(source, read(FORMAL / 'frozen-policy.json')['policies'][NAMES['gtrs']])
    for name, path in POLICIES.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        data = {'name': name, 'rule': RULES[name], 'original_policy': str(source.relative_to(TASK)),
                'original_sha256': digest(source), 'readout_sha256': digest(READOUT)}
        if path.exists() and read(path) != data:
            raise ValueError('Post-NAVTEST prespecified readout grid changed')
        if not path.exists():
            write(path, data)
    registered = OUTPUT / 'frozen-policy.json'
    if not registered.exists():
        write(registered, {'registered_after_first_full_navtest': digest(old_primary),
                           'before_variant_full_navtest': utc(), 'first_gtrs_v2': score,
                           'attempts': {name: digest(path) for name, path in POLICIES.items()},
                           'selection': 'Highest full native v2 among these three fixed rules; must meet 92.',
                           'teacher_weights_fixed': True, 'navsafe_feedback_used': False})


def produce():
    setup()
    sys.path[:0] = [str(TASK / 'src/edge_proposals'), str(TASK / 'src/edge_evening'), str(TASK / 'src')]
    from full_eval import external_observation
    import official

    torch.set_num_threads(8)
    frozen = OUTPUT / 'frozen-policy.json'
    stamp = read(frozen)
    mapped, aux, binding = external_observation('sft-g2', 'TEST')
    if len(mapped.tokens) != 12146:
        raise ValueError('Post-NAVTEST readouts require the same complete native roster')
    for name, path in POLICIES.items():
        verify(path, stamp['attempts'][name])
    net = AdaptiveReadout(POLICIES)
    commands = {key: [] for key in POLICIES}
    for start in range(0, len(aux), 48):
        idx = np.arange(start, min(start + 48, len(aux)))
        x = mapped.gather(idx)
        for name, poses in net.details(x['z'], x['query'], aux[idx]).items():
            commands[name].append(poses)
    V2.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, blocks in commands.items():
        poses = np.concatenate(blocks)
        if poses.shape != (len(aux), 8, 3) or not np.isfinite(poses).all():
            raise ValueError('Invalid complete adaptive v2 output')
        path = V2 / (name + '.json')
        tmp = path.with_suffix('.pending')
        with tmp.open('w') as handle:
            json.dump(dict(zip(mapped.tokens.tolist(), poses.tolist(), strict=True)), handle, allow_nan=False, separators=(',', ':'))
        tmp.replace(path)
        files[name] = digest(path)
    write(V2 / 'exports.json', {'bound': digest(frozen), 'rows': len(aux), 'aliases': {key: key for key in files},
                               'files': files, 'source_binding': binding})
    official.ROOT = OUTPUT
    official.score('TEST', 'v2')
    proof = read(V2 / 'v2-verified.json')
    if proof['rows'] != 12146 or set(proof['scores']) != set(POLICIES):
        raise ValueError('Not the full planned readout search')
    name = max(proof['scores'], key=proof['scores'].get)
    write(V2 / 'B-decision.json', {'nominee': name, 'value': proof['scores'][name], 'qualifies': proof['scores'][name] >= 92,
                                   'policy': str(POLICIES[name]), 'policy_sha256': digest(POLICIES[name]),
                                   'rows': proof['rows'], 'first_scores': read(SOURCE / 'B-decision.json')['scores'],
                                   'additional_v2_attempts': proof['scores'], 'teacher_configurations': 1,
                                   'native': digest(V2 / 'v2-verified.json'), 'decision_utc': utc()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('setup', 'run'))
    choice = parser.parse_args().stage
    (setup if choice == 'setup' else produce)()
