"""Load the released G2 heads inside the HUGSIM actor without training-time imports."""

from importlib.util import module_from_spec, spec_from_file_location
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


TASK = Path(__file__).resolve().parents[2]
PACKAGE = TASK / "delivery/edge-g2-94-92"
ROOT = TASK / "runtime/edge-evening/policies"
RESEARCH = TASK / "research/edge-hug-control-diagnostic.md"
GATED = "behavior-pull-e80-r400"
ARMS = {"local-nominee": GATED, "local-hard-behavior": "hard-behavior", "local-same-epsilon-ungated": "same-epsilon-ungated"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if read(path) != value:
            raise ValueError(f"The frozen actor record changed at {path}")
        return
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def register():
    dependencies = [PACKAGE / "policy.json", PACKAGE / "predict.py", PACKAGE / "edge_g2_core.py", RESEARCH]
    for alias, mode in ARMS.items():
        origin = ROOT / alias / "hug-entry.json"
        home = origin.parent / "isolated"
        assets = {str(p.relative_to(TASK)): sha(p) for p in [*dependencies, origin]}
        config = home / "policy.json"
        save(config, {"name": alias, "mode": mode, "assets": assets})
        p = Path(__file__).resolve()
        save(home / "hug-entry.json", {"kind": "custom", "method": alias, "plugin": str(p), "plugin_sha256": sha(p),
                                      "weights": str(config), "weights_sha256": sha(config)})


def hard_slot(proposals, scores, direct):
    rows = np.arange(len(proposals))
    utility = scores.mean(-1)
    winner = utility.argmax(1)
    loss = (scores[rows, winner][:, None] - scores).max(-1)
    delta = proposals - direct[:, None]
    heading = delta[..., 2]
    distance = np.linalg.norm(delta[..., :2], axis=-1).mean(-1) + 1.5 * np.abs(np.arctan2(np.sin(heading), np.cos(heading))).mean(-1)
    return np.where(loss <= .0025 + 1e-8, distance + 1e-7 * (1 - utility), np.inf).argmin(1)


def ungated(near, direct):
    pair = np.stack((near, direct), axis=1)
    w = np.full(len(near), 1, dtype=np.float32) / 3
    weights = np.column_stack((1-w, w))
    weights = weights / weights.sum(1, keepdims=True)
    xy = (pair[..., :2] * weights[:, :, None, None]).sum(1)
    sine = (np.sin(pair[..., 2]) * weights[:, :, None]).sum(1)
    cosine = (np.cos(pair[..., 2]) * weights[:, :, None]).sum(1)
    return np.concatenate((xy, np.arctan2(sine, cosine)[:, :, None]), axis=-1).astype(np.float32)


class Readout:
    def __init__(self, checkpoint):
        config = read(checkpoint)
        if ARMS[config["name"]] != config["mode"]:
            raise ValueError("The isolated HUG actor rule changed")
        for name, h in config["assets"].items():
            if sha(TASK / name) != h:
                raise ValueError(f"Changed frozen HUG actor dependency {name}")
        spec = spec_from_file_location("edge_g2_hug_inference", PACKAGE / "predict.py")
        api = module_from_spec(spec)
        spec.loader.exec_module(api)
        self.api, self.model, self.mode = api, api.load_policy(), config["mode"]

    @torch.inference_mode()
    def details(self, z, q, u):
        args = self.model.observations(z, q, u)
        poses, logits = self.model.proposals(*args)
        direct = torch.stack([h(*args) for h in self.model.direct], 1)
        mean = self.api.core.decode(self.api.core.encode(direct).mean(1)).numpy()
        p, s = poses.numpy(), logits.sigmoid().numpy()
        original = self.api.choose(p, s, mean)
        rows = np.arange(len(p))
        near = p[rows, original["behavior_slot"]]
        return {"options": {GATED: original["poses"], "hard-behavior": p[rows, hard_slot(p, s, mean)],
                            "same-epsilon-hard": near, "same-epsilon-ungated": ungated(near, mean),
                            "drivor-mean": mean}, "gate": original["applied_pull"]}

    def __call__(self, z, q, u):
        return torch.from_numpy(self.details(z, q, u)["options"][self.mode])


def load_policy(checkpoint_path, device=None):
    return Readout(checkpoint_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register",))
    parser.parse_args()
    register()
