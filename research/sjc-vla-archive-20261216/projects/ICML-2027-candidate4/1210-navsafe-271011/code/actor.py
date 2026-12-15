"""Host-Python actor for the signed single-head B policy."""
from pathlib import Path
import sys


HOME = Path(__file__).resolve().parents[1]
PROJECT = HOME.parent
ARM = 'single-271011-b'
sys.path.insert(0, str(PROJECT / '1202-vla-action-head/src/edge_external'))
import navsafe_policy_server as server
from actor_extension import OnePlan
from policy import G2
sys.path.insert(0, str(PROJECT / '1207-shared-generator-scorers/code'))
from scorer_actor import load_policy


def attach(arm, **settings):
    if arm != ARM:
        raise ValueError('Expected the preregistered single-head policy')
    model = G2('expert', **settings)
    model.arm = arm
    model.head = OnePlan(load_policy(HOME / 'inputs/policy.json'))
    return model


if __name__ == '__main__':
    server.ARMS = (ARM,)
    server.G2 = attach
    server.main()
