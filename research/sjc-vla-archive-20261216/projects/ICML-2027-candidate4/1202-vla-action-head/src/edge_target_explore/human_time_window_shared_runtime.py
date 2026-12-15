"""Use the same numerical forward for endpoint-preserving A and hard v2 B."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
SOURCE = str(TASK / "src/edge_target_explore")
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from human_endpoint_actor import tapered
from human_final_shared_runtime import Forward as CommonForward, Readout


class Forward(CommonForward):
    def __init__(self, manifest):
        if manifest["shared_rule"] != "endpoint-a":
            raise ValueError("Expected the frozen shared endpoint A with hard ePDMS B")
        super().__init__({**manifest, "shared_rule": "plain"})
        if self.rules != {"A": Readout(("v1",), .001, .5), "B": Readout(("v2",), .004, 0.)}:
            raise ValueError("The exact committed score, margin and interpolation rules changed")

    def __call__(self, z, query, aux, roles=("A", "B")):
        if not roles or len(set(roles)) != len(roles) or any(role not in self.rules for role in roles):
            raise ValueError("Choose one or both of the same two released roles")
        if "A" not in roles:
            return super().__call__(z, query, aux, roles)
        base = Readout(("v1",), .001, 0.)
        include_b = (self.rules["B"],) if "B" in roles else ()
        hard, half, *b = self.common.for_readouts(z, query, aux, (base, self.rules["A"], *include_b))
        a = torch.from_numpy(tapered(hard.numpy(), half.numpy()))
        return {"A": a, **({"B": b[0]} if b else {})}


def load_policy(role):
    if role not in ("A", "B"):
        raise ValueError("Choose the fixed A or B deployment role")
    torch.set_num_threads(1)
    instance = Forward(json.loads((HERE / "models.json").read_bytes()))

    def predict(x, q, history):
        return instance(x, q, history, (role,))[role]

    return predict


def run(role, path):
    predict = load_policy(role)
    with np.load(path, allow_pickle=False) as src:
        z, q, h = (torch.from_numpy(src[k]) for k in ("z", "query", "aux"))
        n = len(z)
        if not n or (z.shape, q.shape, h.shape) != ((n, 132, 2048), (n, 2048), (n, 24)):
            raise ValueError("The three causal feature tensors must be nonempty and row-aligned")
        poses = torch.cat([predict(z[i:i + 1], q[i:i + 1], h[i:i + 1]) for i in range(n)]).numpy()
        if poses.shape != (n, 8, 3) or not np.isfinite(poses).all():
            raise ValueError("Expected one finite eight-waypoint command per observation")
        if "tokens" in src:
            if src["tokens"].shape != (n,):
                raise ValueError("Wrong observation token count")
            return {"poses": poses, "tokens": src["tokens"].copy()}
        return {"poses": poses}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("A", "B"))
    p.add_argument("features", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    np.savez(args.output, **run(args.role, args.features))
