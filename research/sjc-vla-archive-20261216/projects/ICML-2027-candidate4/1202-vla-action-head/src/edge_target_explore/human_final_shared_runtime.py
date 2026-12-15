"""Numerical-only A/B deployment over one frozen six-generator human-reference forward."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
for search in (TASK / "src/edge_target_explore", TASK / "delivery/edge-g2-ab-human"):
    if str(search) not in sys.path:
        sys.path.insert(0, str(search))

from run_shared import Readout, SharedForward


def verified(ref):
    path = TASK / ref["path"]
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != ref["sha256"]:
            raise ValueError("A frozen action-head input changed")
    return path


class Forward:
    def __init__(self, manifest):
        for source in manifest["programs"].values():
            verified(source)
        self.mode = manifest["shared_rule"]
        self.rules = {key: Readout(tuple(rule["score_columns"]), rule["epsilon"], rule["alpha"])
                      for key, rule in manifest["readouts"].items()}
        self.settings = manifest.get("rule_settings", {})
        source = manifest["numeric_assets"]
        if self.mode == "bounded":
            from human_bounded_actor import BoundedForward
            if self.rules["B"] != Readout(("v2",), .004, 1/3) or self.settings["radius_m"] != .25:
                raise ValueError("Expected the single registered bounded B")
            self.bounded = BoundedForward(source)
            self.common = self.bounded.common
        elif self.mode in ("plain", "endpoint"):
            self.common = SharedForward(source)
        else:
            raise ValueError("Unknown registered shared readout")

    def __call__(self, z, query, aux, roles=("A", "B")):
        if not roles or len(set(roles)) != len(roles) or any(x not in ("A", "B") for x in roles):
            raise ValueError("Choose A, B, or both distinct released roles")
        selected = [self.rules[role] for role in roles]
        if self.mode == "plain" or "B" not in roles:
            return dict(zip(roles, self.common.for_readouts(z, query, aux, selected), strict=True))
        if self.mode == "bounded":
            radius = self.settings["radius_m"]
            include = (self.rules["A"],) if "A" in roles else ()
            plain, bounded, _ = self.bounded.bank(z, query, aux, fixed=include, caps=(radius,))
            return {**({"A": plain[1]} if include else {}), "B": bounded[radius]}
        from human_endpoint_actor import tapered
        b = self.rules["B"]
        hard = Readout(b.score_columns, b.epsilon, 0.)
        include = (self.rules["A"],) if "A" in roles else ()
        hard_B, soft_B, *a = self.common.for_readouts(z, query, aux, (hard, b, *include))
        corrected = torch.from_numpy(tapered(hard_B.numpy(), soft_B.numpy()))
        return {**({"A": a[0]} if a else {}), "B": corrected}


def load_policy(role):
    if role not in ("A", "B"):
        raise ValueError("Choose one released role")
    torch.set_num_threads(1)
    manifest = json.loads((HERE / "models.json").read_bytes())
    forward = Forward(manifest)

    def predict(z, query, aux):
        return forward(z, query, aux, (role,))[role]

    return predict


def run(role, path):
    predict = load_policy(role)
    with np.load(path, allow_pickle=False) as source:
        z, q, h = (torch.from_numpy(source[k]) for k in ("z", "query", "aux"))
        count = len(z)
        if not count or (z.shape, q.shape, h.shape) != ((count, 132, 2048), (count, 2048), (count, 24)):
            raise ValueError("Expected real aligned input features with shapes [N,132,2048], [N,2048], [N,24]")
        poses = torch.cat([predict(z[i:i + 1], q[i:i + 1], h[i:i + 1]) for i in range(count)]).numpy()
        if poses.shape != (count, 8, 3) or not np.isfinite(poses).all():
            raise ValueError("Actuator must return one finite eight-waypoint plan for each causal input")
        if "tokens" in source:
            if source["tokens"].shape != (count,):
                raise ValueError("Optional observation identifiers must align with the feature rows")
            return {"poses": poses, "tokens": source["tokens"].copy()}
        return {"poses": poses}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("A", "B"))
    p.add_argument("features", type=Path)
    p.add_argument("output", type=Path)
    cli = p.parse_args()
    np.savez(cli.output, **run(cli.role, cli.features))
