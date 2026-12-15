"""The shared human-reference A readout with one of two signed v1 margins."""

import json
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parents[2]
PACKAGE = TASK / 'delivery/edge-g2-ab-human'
for path in (TASK / 'src/edge_target_explore', PACKAGE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from navhard_selector_actor import checked
from run_shared import Readout, SharedForward


PROPOSALS = {'e025-a33': .00025, 'e000-a33': 0.}


def load_policy(checkpoint_path, device=None):
    policy = json.loads(Path(checkpoint_path).read_bytes())
    checked(policy['implementation'])
    epsilon = PROPOSALS[policy['label']]
    if policy['readout'] != {'score_columns': ['v1'], 'epsilon': epsilon, 'alpha': 1/3}:
        raise ValueError('Expected a signed v1 margin and fixed 1/3 human-reference correction')
    actor = SharedForward(policy['numeric_assets'])
    rule = Readout(('v1',), epsilon, 1/3)

    def predict(z, query, aux):
        return actor.for_readouts(z, query, aux, (rule,))[0]

    return predict
