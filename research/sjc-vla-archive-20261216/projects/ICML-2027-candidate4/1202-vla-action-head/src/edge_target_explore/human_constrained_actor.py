"""Use current proposal scores to enforce an independent secondary-score tolerance."""

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[2]
package = str(TASK / "delivery/edge-g2-ab-human")
if package not in sys.path:
    sys.path.insert(0, package)

from run_shared import Readout, SharedForward


@dataclass(frozen=True)
class ConstrainedReadout:
    score_columns: tuple[str, ...]
    epsilon: float
    alpha: float
    secondary_delta: float

    def native(self):
        if not 0 <= self.secondary_delta <= 1:
            raise ValueError("Secondary tolerance is a difference of probability scores")
        if self.secondary_delta < 1 and len(self.score_columns) != 1:
            raise ValueError("A real secondary-score constraint requires exactly one main column")
        return {**Readout(self.score_columns, self.epsilon, self.alpha).native(),
                "secondary_delta": self.secondary_delta}


def constrain(scores, rule):
    """Return the actual finite eligible sets and unchanged main-column score vector."""
    primary = ("v1", "v2").index(rule["column"])
    secondary = scores[..., 1-primary]
    legal = secondary.max(axis=1, keepdims=True) - secondary <= rule["secondary_delta"] + 1e-8
    main = scores[..., primary]
    filtered = np.where(legal, main, -np.inf)
    top = filtered.max(axis=1, keepdims=True)
    near = legal & (top - main <= rule["epsilon"] + 1e-8)
    return primary, legal, near, filtered


class ConstrainedForward(SharedForward):
    def __init__(self, assets, auditing=False):
        super().__init__(assets)
        original = self.ensemble.original.apply
        self.audit = [] if auditing else None

        def choose(poses, scores, rule):
            # Both original actors enter the same function with an unrestricted secondary column.
            if rule.get("secondary_delta", 1.) == 1:
                if self.audit is not None:
                    self.audit.append((64, -1))
                return original(poses, scores, rule)
            primary, legal, near, filtered = constrain(scores, rule)
            effective = scores.copy()
            effective[..., primary] = filtered
            if self.audit is not None:
                self.audit.append((int(legal.sum()), int(near.sum())))
            return original(poses, effective, rule)

        self.ensemble.original.apply = choose


    def __call__(self, z, query, aux, score_columns, epsilon, alpha, secondary_delta=1.):
        rule = ConstrainedReadout(tuple(score_columns), epsilon, alpha, secondary_delta)
        return self.for_readouts(z, query, aux, (rule,))[0]


def load_policy(path, device=None):
    data = json.loads(Path(path).read_bytes())
    rule = data["readout"]
    actor = ConstrainedForward(data["assets"])
    def predict(z, query, aux):
        return actor(z, query, aux, **rule)

    return predict
