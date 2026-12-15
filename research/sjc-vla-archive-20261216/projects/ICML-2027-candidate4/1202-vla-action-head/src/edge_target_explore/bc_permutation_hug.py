"""Replay the first registered score permutation on matched real HUGSIM observations."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import anchor_hug
from bc_permutation import ACTOR, FIRST, ROOT, WAYMO_BASE, bind, digest, lock, read, unchanged
from hug_panel import CONTROLLER, HOME
from hug_panel_replication import paired
from hug_search import RUNTIME, episode


RELEASE = ROOT / 'HUG/release.json'


def model(name):
    frozen = lock()
    if name != FIRST or frozen['single_prespecified_HUG'] != name:
        raise ValueError('Only the first registered seed is a real closed-loop control')
    recorded = frozen['arms'][name]['entry']
    entry = ROOT.parents[2] / recorded['path']
    if bind(entry) != recorded:
        raise ValueError('Changed physical HUGSIM actor registration')
    doc = read(entry)
    path = Path(doc['weights'])
    if digest(path) != doc['weights_sha256'] or digest(ACTOR) != doc['plugin_sha256']:
        raise ValueError('Changed physical HUGSIM readout')
    unchanged(HOME / name / 'hug-entry.json', doc)
    return name, path


def launch(stage):
    accepted = read(ROOT / 'online-parity.json')
    unchanged(ROOT / 'hug-proofs' / (FIRST + '.json'), accepted)
    with (patch.object(anchor_hug, 'ROOT', ROOT), patch.object(anchor_hug, 'model', model),
          patch.object(anchor_hug, 'ACTOR', ACTOR), patch.object(anchor_hug, 'SELECTION', RELEASE)):
        anchor_hug.launch(FIRST, stage)


def compare(stage):
    panel = anchor_hug.roster()
    if stage == 'gate':
        cases = panel
    elif stage == 'full':
        cases = read(Path(anchor_hug.hug.simulator_run.POPULATION))
    else:
        raise ValueError('Pair only the registered target panel or full population')
    keys = [c['scenario_id'] for c in cases]
    values, receipts = {}, {}
    for arm in (FIRST, WAYMO_BASE):
        output = RUNTIME / arm / stage
        accept = output / 'complete.json'
        final = read(accept)
        if (final['scenes'] != len(cases) or final['controller'] != CONTROLLER or final['devices'] != 16):
            raise ValueError('HUGSIM needs the same complete true native inputs and corrected controller')
        values[arm] = dict(episode(output / 'episodes' / arm / key / 'accepted.json') for key in keys)
        receipts[arm] = bind(accept)
    sources = defaultdict(list)
    for row in cases:
        sources[row['dataset']].append(row['scenario_id'])
    outcome = {'seed': lock()['arms'][FIRST]['seed'], 'cases': len(cases), 'controller': CONTROLLER,
               'scope': stage, 'native': receipts,
               'aggregates': {arm: {metric: float(np.mean([v['metrics'][metric] for v in data.values()]))
                                    for metric in ('hdscore', 'rc', 'pdms', 'nc', 'dac', 'ttc', 'c')}
                              for arm, data in values.items()},
               'learned_minus_permuted': paired(values, WAYMO_BASE, FIRST, keys),
               'sources': {k: paired(values, WAYMO_BASE, FIRST, rows) for k, rows in sources.items()}}
    unchanged(ROOT / 'HUG' / (stage + '-paired.json'), outcome)
    if stage == 'gate':
        unchanged(RELEASE, {'full_nomination': FIRST, 'required_first_registered_seed': True,
                            'panel_receipt': bind(ROOT / 'HUG/gate-paired.json'), 'pending_resource_slot': True})
    print(outcome, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('smoke', 'gate', 'full', 'pair-gate', 'pair-full'))
    action = cli.parse_args().action
    if action.startswith('pair-'):
        compare(action.split('-', 1)[1])
    else:
        launch(action)
