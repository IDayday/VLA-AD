"""Evaluate the direct token and ordinary selected requests without looking up outcomes."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch
import torch
from curve import route
import intent_grpo
import pilot_eval
import pilot_pool
from solo import load_readouts
from matched import rules
from export_bridge import file_sha
from prepare import EPOCHS

ARMS = ("joint", "explicit")
NAMES = (
    "jointAuto",
    "jointRaw",
    "jointMatch",
    "jointOnly",
    "explicitRaw",
    "explicitMatch",
    "explicitOnly",
)


def resolve(root, name, epoch):
    assert epoch == EPOCHS
    base = "joint" if name.startswith("joint") else "explicit"
    assert name in NAMES + ARMS
    out = root / "training" / base
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["protocol"] == file_sha(Path(__file__).with_name("protocol.md"))
    end = json.loads((out / "done.json").read_text())
    file = out / f"epoch{epoch}.ckpt"
    assert file_sha(file) == end["final"]
    return file, end["final"]


def load_heads():
    proof = json.loads(
        (Path(os.environ["QROOT"]) / "matched/50/verified.json").read_text()
    )["full"]
    return load_readouts(Path(os.environ["P1"]) / "matched-value/50", proof["frozen"])


def policy(name, heads):
    def choose(a, x):
        if name == "jointAuto":
            assert a.action_head.model.timestep_encoder.intent.weight[8].norm() > 0
            return torch.full((1,), 8, dtype=torch.long, device="cuda")
        if name.endswith("Raw"):
            return route(a, x).argmax(1)
        parts = []

        def save(_, v):
            parts.append(v[0])

        h = a.action_head.route
        with h.register_forward_pre_hook(save), h[-1].register_forward_pre_hook(save):
            p = route(a, x).softmax(1)
        obs = torch.cat([*parts, p], 1).float().cpu()
        assert obs.shape == (1, 1760)
        y = (
            torch.stack([f(((obs - m) / s).clip(-6.0, 6.0)) for f, m, s in heads])
            .mean(0)
            .numpy()
        )
        new = rules(y, p.cpu().numpy())
        assert name.endswith(("Match", "Only"))
        return torch.as_tensor(
            new[:, 1 if name.endswith("Match") else 2], dtype=torch.long, device="cuda"
        )

    return choose


def run(a):
    if a.mode == "single":
        heads = load_heads()
        for name in a.arms:
            assert name in NAMES
            with (
                patch.object(pilot_eval, "resolve", resolve),
                patch.object(intent_grpo, "choose", policy(name, heads)),
            ):
                pilot_eval.produce(a.root, name, EPOCHS)
    elif a.mode in ("pools", "repeat"):
        assert all(k in ARMS for k in a.arms)
        a.tags = [f"{s}-{EPOCHS}" for s in a.arms]
        with patch.object(pilot_pool, "resolve", resolve):
            if a.mode == "pools":
                pilot_pool.run(a)
            else:
                from repeat_pool import expand

                expand(a)
    else:
        assert a.mode == "score" and not os.environ.get("CUDA_VISIBLE_DEVICES")
        pilot_eval.results(a.root, [f"{s}-{EPOCHS}" for s in a.arms], a.workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("single", "score", "pools", "repeat"))
    p.add_argument("arms", nargs="+", choices=NAMES + ARMS)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--workers", type=int, default=15)
    run(p.parse_args())
