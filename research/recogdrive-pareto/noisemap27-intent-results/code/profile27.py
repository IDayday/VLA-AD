"""Measure a full camera branch + request + sampler. Existing VLM tokens are inputs."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import curve
import extract
import numpy as np
import pack26
import policy27
import table
import torch
from export_bridge import cohort
from live27 import OUT, execute, load_adapter, tick
from PIL import Image

sys.path.insert(0, str(Path(os.environ["P"]) / "noisemap26-visual-results/code"))
from unittest.mock import patch

from tower import tower as load_tower


def tower(args):
    # Transformers' optional Hub kernels conflict with the local Hub dataclasses.
    with patch.dict(sys.modules, {'kernels': None}):
        return load_tower(args)


@torch.inference_mode()
def run(mode):
    extract.device()
    device = torch.device("cuda")
    rows = cohort()[128:]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    base = OUT / "current"
    name = json.loads((base / "lock.json").read_bytes())["primary"]
    if mode == "parent":
        dec = policy27.Decision(Path(os.environ["OLD"]) / "Dense4096", 1, device)
        name = "Dense4096"
        model_sha = None
    else:
        dec = policy27.load_model(base / name, name, "current", device)[0]
        net, model_sha = tower(SimpleNamespace(model=Path(os.environ["VISION"])))
        net.to(device)
        root = Path(os.environ["R26"])
        manifest = root / "dev.npz"
        folder = root / "dev-vision"
        ids, _, slots, paths, images, _ = pack26.index(folder, manifest)
        lookup = dict(zip(ids, paths[slots[:, 3]]))
        assert all(
            v["model"] == model_sha
            for v in json.loads((folder / "COMPLETE.json").read_bytes())["shards"]
        )
    d0, _ = table.load("D0")
    net2 = load_adapter("good")[0] if mode == "good" else None
    elapsed = []
    for j, row in enumerate(list(rows[:8]) + list(rows)):
        if j == 8:
            torch.cuda.reset_peak_memory_stats()
        token = str(tokens[row])
        x = curve.read(row, token)
        t = x["last_hidden_state"]
        e = torch.cat(
            (
                x["history_trajectory"].flatten(1),
                x["status_feature"],
                x["high_command_one_hot"],
            ),
            1,
        )
        eps = torch.tensor(
            curve.rng(token, 91, "control").standard_normal((6, 1, 8, 3)),
            device=device,
            dtype=torch.float,
        )
        a = tick()
        if mode == "parent":
            b = c = a
            z = dec.bind(t, e).v.argmax(1)
        else:
            with Image.open(Path(images) / lookup[row]) as im:
                rgb = im.convert("RGB").resize((420, 252), Image.Resampling.BICUBIC)
                arr = (
                    np.asarray(rgb, np.float32) / 255
                    - np.array([0.485, 0.456, 0.406], np.float32)
                ) / np.array([0.229, 0.224, 0.225], np.float32)
            pixels = (
                torch.from_numpy(arr[None])
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.bfloat16)
            )
            b = tick()
            grid = torch.as_tensor(
                pack26.encode(net, pixels, "internvl"), device=device
            )
            c = tick()
            z = dec(t, e, grid).argmax(1)
        d = tick()
        plan = execute(net2, d0, x, eps, t, e, z)
        end = tick()
        assert np.isfinite(plan).all()
        elapsed.append([b - a, c - b, d - c, end - d, end - a])
    ms = 1000 * np.array(elapsed[8:])
    summary = dict(
        route=name,
        mode=mode,
        model_sha=model_sha,
        frames=len(rows),
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        stages_ms={
            k: [float(v.mean()), *np.percentile(v, [50, 95]).tolist()]
            for k, v in zip(
                ("read_preprocess", "vision", "route", "DDIM", "total"), ms.T
            )
        },
    )
    with (OUT / f"profile-{mode}.json").open("x") as f:
        json.dump(summary, f, indent=1)
    print(summary)


if __name__ == "__main__":
    run(sys.argv[1])
