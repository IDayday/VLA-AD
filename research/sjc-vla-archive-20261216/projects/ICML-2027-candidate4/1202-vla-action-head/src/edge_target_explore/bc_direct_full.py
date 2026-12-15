"""Run the newly authorized full pure-BC fairness control while preserving the original panel decision."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

import anchor_control_hug as control
from anchor_hug import CONTROLLER, ROOT, RUNTIME, hug, roster
from hug_pairs import load
from hug_panel_replication import paired
from hug_search import digest, read, unchanged


NAME = 'bc-mean-pure-control'
CURRENT = 'anchor-bc-mean-joint-a33'
FULL = control.OUT / 'full-approved-after-panel.json'


def register():
    prior = control.AUTHORITY
    if read(prior)['full_nomination'] is not None:
        raise ValueError('Use the existing automatically authorized full baseline when available')
    main = ROOT / 'hug-full-accepted.json'
    release = {'full_nomination': NAME, 'authorization': 'Full matched same-BC-weight fairness comparison after the pure Waymo finding and uncertain matched HUGSIM panel.',
               'previous_decision': digest(prior), 'panel': digest(control.OUT / 'panel.json'), 'mixed_full': digest(main)}
    if not FULL.is_file():
        unchanged(FULL, {**release, 'registered_utc': datetime.now(timezone.utc).isoformat()})
    if {k: v for k, v in read(FULL).items() if k != 'registered_utc'} != release:
        raise ValueError('The amended matched scientific comparison changed')


def launch():
    register()
    with patch.object(control, 'AUTHORITY', FULL):
        control.launch(NAME, 'full')


def audit():
    register()
    pure = 'anchor-' + NAME
    names = (CURRENT, pure, 'expert')
    index = {r['scenario_id']: r for r in read(Path(hug.simulator_run.POPULATION))}
    evidence, fore = {}, {}
    scope = sorted(index)
    subsets = {d: [k for k in scope if index[k]['dataset'] == d] for d in {r['dataset'] for r in index.values()}}
    panel = sorted(r['scenario_id'] for r in roster())
    subsets.update(full=scope, selection_panel_32=panel, others_404=[k for k in scope if k not in panel])
    for arm in names:
        path = RUNTIME / arm / 'full'
        received = load(CONTROLLER, arm, path, path / 'complete.json')
        if received is None or len(received['episodes']) != 436 or set(received['episodes']) != set(scope):
            raise ValueError('Complete matched native episodes are required')
        evidence[arm] = received['episodes']
        fore[arm] = received['proof']
    out = {}
    for title, subset in subsets.items():
        means = {arm: {k: float(np.mean([evidence[arm][s]['metrics'][k] for s in subset]))
                       for k in ('hdscore', 'rc', 'pdms', 'nc', 'dac', 'ttc', 'c')} for arm in names}
        out[title] = {'metrics': means, 'mixed_minus_pure': paired(evidence, CURRENT, pure, subset),
                      'pure_minus_expert': paired(evidence, pure, 'expert', subset)}
    if out['full']['mixed_minus_pure']['reconstructions'] != 81:
        raise ValueError('Full corrected-heading reconstructions are incomplete')
    unchanged(control.OUT / 'full-paired.json', {'amended_decision': digest(FULL), 'native_receipts': fore, 'protocol': CONTROLLER,
              'coverage': 436, 'no_AB_eligibility': True, 'groups': out})
    print(out['full'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'launch', 'pair'))
    a = parser.parse_args()
    {'register': register, 'launch': launch, 'pair': audit}[a.action]()
