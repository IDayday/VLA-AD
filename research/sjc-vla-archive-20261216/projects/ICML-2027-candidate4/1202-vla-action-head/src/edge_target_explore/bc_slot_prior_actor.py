"""Keep the observed proposal count but use one source-frozen slot ordering."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_actor import Actor as AvgActor
from bc_modes_actor import blend
from bc_permutation_actor import eligibility, nearest_slots


def choose(paths, scores, ordering, rule):
    """Transfer eligibility to the first K slots in the fixed order."""
    learned = eligibility(scores, rule)
    count = learned.sum(1)
    ranking = np.argsort(ordering)
    fixed = ranking[None] < count[:, None]
    rank_score = (1. - ranking.astype(np.float32) / 63)
    selected = nearest_slots(paths, np.broadcast_to(rank_score[None, :, None], scores.shape), fixed)
    result = blend(paths[np.arange(len(paths)), selected], paths[:, 64])
    return result, learned, fixed, selected


class Actor(AvgActor):
    def __init__(self, checkpoint_path):
        super().__init__(checkpoint_path)
        config = json.loads(Path(checkpoint_path).read_bytes())
        self.order = np.asarray(config['slot_order'], dtype=np.int64)
        if not np.array_equal(np.sort(self.order), np.arange(64)) or len(self.references) != 3:
            raise ValueError('Fixed slot order or matched original three-reference head changed')

    @torch.inference_mode()
    def parts(self, z, query, aux):
        state = self.model.observations(z, query, aux)
        proposals, confidence = self.model.proposals(*state)
        direct = self.core.decode(self.core.encode(torch.stack([r(*state) for r in self.references], dim=1)).mean(1))
        return np.concatenate((proposals.numpy(), direct.numpy()[:, None]), axis=1), confidence.sigmoid().numpy()

    @torch.inference_mode()
    def __call__(self, z, query, aux):
        paths, confidence = self.parts(z, query, aux)
        return torch.from_numpy(choose(paths, confidence, self.order, self.rule)[0])


def load_policy(checkpoint_path, device=None):
    return Actor(checkpoint_path)
