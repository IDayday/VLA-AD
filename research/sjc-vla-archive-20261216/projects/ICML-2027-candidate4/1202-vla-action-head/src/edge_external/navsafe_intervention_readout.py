"""Change one frozen source readout at a common NavSafe handoff."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from policy import RUNTIME, TASK, fingerprint, read, sha


ORIGINAL = 'hard-behavior'
MATCHED = 'same-epsilon-hard'
PULL = 'behavior-pull-e80-r400'


class Readout:
    def __init__(self, plan):
        source = str(TASK / 'src/edge_evening')
        sys.path.insert(0, source)
        from dense_eval import Base
        from local_consensus import predict_batch
        from local_controls import commands

        self.source = Base()
        self.preexisting = predict_batch
        self.compare = commands
        self.when = plan['trigger_frame'] * 100_000
        self.treatment = os.environ['EDGE_NAVSAFE_BRANCH_READOUT']
        self.decision_time = None
        self.audit_path = Path(os.environ['EDGE_NAVSAFE_BRANCH_READOUT_AUDIT'])
        if self.treatment not in plan['readouts']:
            raise ValueError('Branch option is outside this predeclared readout comparison')

    @torch.inference_mode()
    def __call__(self, positions, queries, state):
        trajectories, _, scores, _ = self.source(positions.cpu(), queries.cpu(), state.cpu())
        poses, prior = trajectories.numpy(), scores.numpy()
        selection = ORIGINAL
        treatment_enabled = self.decision_time == self.when
        if treatment_enabled:
            predictions = self.preexisting(poses, prior, [ORIGINAL, PULL])
            tracks, is_gated, _, hard08, _ = self.compare(poses, prior)
            if not np.array_equal(predictions[PULL], tracks[PULL]):
                raise ValueError('Existing source nominee differs from its author-frozen same-epsilon comparison')
            paths = {**predictions, MATCHED: tracks[MATCHED]}
            selection = self.treatment
            result = paths[selection]
            witness = {'gated_blend_active': bool(is_gated.item()), 'same_epsilon_center_index': int(hard08.item()),
                       'candidate_plan_sha256': {name: fingerprint(value) for name, value in paths.items()}}
        else:
            result = self.preexisting(poses, prior, [ORIGINAL])[ORIGINAL]
            witness = {}
        row = {'time_us': self.decision_time, 'one_replan_treatment': treatment_enabled, 'readout': selection,
               'output_plan_sha256': fingerprint(result), **witness}
        with self.audit_path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        return torch.from_numpy(result)


def load_policy(checkpoint, device):
    plan = read(Path(checkpoint))
    if plan['source_actor_lock_sha256'] != sha(RUNTIME / 'local-consensus-actors.json'):
        raise ValueError('The identical source-frozen candidate and hard readout are required')
    return Readout(plan)
