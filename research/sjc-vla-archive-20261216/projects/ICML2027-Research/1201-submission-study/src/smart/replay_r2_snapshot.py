"""Replay the original and fixed bmm using a saved pre-forward actor snapshot."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle

import numpy as np
import torch

import token_bounds as old
import token_bounds_r3 as fixed
from official import SMART, sha256


def replay(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
    codes = SMART / "smart/tokens/cluster_frame_5_2048.pkl"
    with codes.open("rb") as stream:
        source = pickle.load(stream)
    library = {"veh": torch.cat((torch.from_numpy(source["token_all"]["veh"][:, :5]).float(),
                                 torch.from_numpy(source["token"]["veh"][:, None]).float()), dim=1)}
    with np.load(path, allow_pickle=False) as snapshot:
        actor = old.ActorInput(0, "veh", torch.from_numpy(snapshot["anchor"]).to(device),
                               torch.from_numpy(snapshot["heading"]).to(device),
                               tuple(snapshot["current"]), tuple(snapshot["active"]))
        ego = snapshot["ego"]
        r2, _ = old.decode_library(library, actor, len(ego))
        r3, _ = fixed.decode_library(library, actor, len(ego))
        cpu_actor = replace(actor, anchor=actor.anchor.cpu(), heading=actor.heading.cpu())
        cpu, _ = old.decode_library(library, cpu_actor, len(ego))
        actor_dims = np.asarray(actor.current[3:5])

    def summary(trajectory):
        margins = old.reach_margins(trajectory, actor_dims, ego)
        return {"finite": bool(np.isfinite(trajectory).all()),
                "aabb_safe": bool(old.aabb_disjoint(trajectory, actor_dims, ego)),
                "sat_safe": bool((margins > old.EPS).all()),
                "min_sat_margin_m": float(margins.min()),
                "max_xy_axis_difference_vs_cpu_m": np.max(np.abs(trajectory[..., :2] - cpu[..., :2]), axis=(0, 1)).tolist()}

    return {"fixture": str(path), "fixture_sha256": sha256(path), "codebook_sha256": sha256(codes),
            "device": str(device), "torch": torch.__version__, "circle_safe": bool(old.simple_radius(library, actor, ego)),
            "r2": summary(r2), "r3": summary(r3), "cpu": summary(cpu)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    print(json.dumps([replay(path) for path in args.snapshot], indent=2, allow_nan=False))
