"""Execute the originally signed pilot using its existing JSON-normalized contract."""

import argparse
from pathlib import Path
from unittest.mock import patch

from anchor_explore import read
from bc_expand import bind
import navhard_selector_fit as pilot


def original():
    frozen=read(pilot.ROOT/'fit-contract.json')
    files={'training':Path(pilot.__file__),'frozen_source_and_roles':pilot.LOCK,
           'selector_architecture':Path(pilot.__file__).with_name('navhard_selector_actor.py')}
    if any(frozen[k]!=bind(path) for k,path in files.items()) or frozen['same_seeds']!=list(pilot.SEEDS):
        raise ValueError('The original source pilot contract changed')
    return frozen


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('features','fit'))
    action=p.parse_args().phase
    with patch.object(pilot,'contract',original):
        {'features':pilot.features,'fit':pilot.fit}[action]()
