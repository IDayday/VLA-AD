"""Private decode only. No scores used, one actor at a time per worker."""

import argparse
import hashlib
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import curve
import extract
import intent_model
import numpy as np
import solo
import table
import torch
from execution27 import Adapter, adapted
from export_bridge import cohort, file_sha

OUT = Path(os.environ["OUT"])
KEYS = [91, 137, *range(270101, 270107)]
ACTORS = ["off", "control", "good", "neg"]


def forced(net, agent, x, token, t, e):
    # Same batching and context as curve.run. Ignore its extra solo slot.
    original = agent.action_head.get_action

    def wrapped(*args, **kwargs):
        z = intent_model.ACTIVE.get()[0]
        with adapted(agent, net, t.expand(len(z), -1, -1), e.expand(len(z), -1), z):
            return original(*args, **kwargs)

    scope = (
        patch.object(agent.action_head, "get_action", side_effect=wrapped)
        if net
        else nullcontext()
    )
    with scope:
        p, _ = curve.run(agent, x, token, KEYS, 0, False)
    assert p.shape == (65, 8, 3)
    return p[:-1].reshape(8, 8, 8, 3)


def execute(net, agent, x, eps, t, e, z):
    scope = adapted(agent, net, t, e, z) if net else nullcontext()
    with scope:
        return solo.solve(agent, x, eps, int(z.item()))


def load_adapter(name):
    p = OUT / "execution" / name
    d = torch.load(p / "adapter.pt", map_location="cpu", weights_only=True)
    info = json.loads((p / "fit.json").read_bytes())
    assert info["sha"] == file_sha(p / "adapter.pt") and info["meta"] == d["meta"]
    assert info["meta"]["arm"] == name and info["meta"]["steps"] == 1024
    net = Adapter().cuda().eval()
    net.load_state_dict(d["weights"])
    return net, info["sha"]


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def main(a):
    extract.device()
    torch.set_num_threads(1)
    dest = OUT / a.part
    dest.mkdir(exist_ok=True)
    path = dest / f"p{a.rank}.npz"
    assert not path.exists() and 0 <= a.rank < a.world
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    assert (
        Path(os.environ["FEATURE_LOCAL"]) / "complete"
    ).read_text().strip() == hashlib.sha256(tokens.tobytes()).hexdigest()
    rows = cohort()[128:]
    if a.part == "extra":
        rows = np.load(Path(os.environ["P1"]) / "attribution/e50/frozen/panel-1.npz")[
            "ids"
        ]
    ids = rows[a.rank :: a.world]
    d0, h = table.load("D0")
    neg, g = table.load("neg")
    sig = dict(off=h, neg=g)
    assert h == json.loads((OUT / "identity.json").read_bytes())["archive"]
    networks = {"off": None, "neg": None}
    for name in ("control", "good"):
        networks[name], sig[name] = load_adapter(name)
    if a.part == "single":
        import policy27

        base = OUT / "current"
        lock = json.loads((base / "lock.json").read_bytes())
        device = torch.device("cuda")
        dec = policy27.Decision(Path(os.environ["OLD"]) / "Dense4096", 1, device)
        sig["Dense4096"] = dec.signature
        models = {}
        for name in policy27.ARMS:
            models[name], sig[name], _ = policy27.load_model(
                base / name, name, "current", device
            )
        assert all(sig[k] == v for k, v in lock["weights"].items())
        camera = policy27.visual(rows, tokens[rows].astype(str), True)
        arms = [(r, m) for r in ("Dense4096", *models) for m in ACTORS[:3]]
        arms += [("native", "off"), ("native", "neg"), ("Dense4096", "neg")]
    else:
        arms = [("forced", m) for m in ACTORS]
    plans = []
    labels = []
    speed = []
    checks = []
    for j, i in enumerate(ids):
        token = str(tokens[i])
        x = curve.read(i, token)
        t = x["last_hidden_state"]
        e = torch.cat(
            (
                x["history_trajectory"].flatten(1),
                x["status_feature"],
                x["high_command_one_hot"],
            ),
            1,
        )
        if a.part == "single":
            front = torch.as_tensor(camera[i][0][3][None], device="cuda")
        ps = []
        zs = []
        elapsed = []
        for r, m in arms:
            agent = neg if m == "neg" else d0
            net = networks[m]
            if r == "forced":
                p = forced(net, agent, x, token, t, e)
                if j == 0:
                    eps = torch.tensor(
                        curve.rng(token, 91, "control").standard_normal((6, 1, 8, 3)),
                        device="cuda",
                        dtype=torch.float,
                    )
                    ref = execute(
                        net, agent, x, eps, t, e, torch.tensor([0], device="cuda")
                    )
                    checks.append(np.abs(p[0, 0] - ref).max())
                    np.testing.assert_allclose(p[0, 0], ref, atol=3e-4, rtol=1e-4)
                ps.append(p)
                continue
            pp = []
            zz = []
            costs = []
            for key in KEYS:
                eps = torch.tensor(
                    curve.rng(token, key, "control").standard_normal((6, 1, 8, 3)),
                    device="cuda",
                    dtype=torch.float,
                )
                start = tick()
                if r == "native":
                    logits = curve.route(agent, x)
                elif r == "Dense4096":
                    logits = dec.bind(t, e).v
                else:
                    logits = models[r](t, e, front)
                z = logits.argmax(1)
                mid = tick()
                pp.append(execute(net, agent, x, eps, t, e, z))
                end = tick()
                zz.append(z.item())
                costs.append([mid - start, end - mid])
            ps.append(pp)
            zs.append(zz)
            elapsed.append(costs)
        plans.append(ps)
        labels.append(zs)
        speed.append(elapsed)
        if j % 4 == 0:
            print(j, len(ids), time.time(), flush=True)
    assert np.isfinite(plans).all()
    with path.open("xb") as f:
        np.savez(
            f,
            row=ids,
            keys=KEYS,
            arms=arms,
            sig=json.dumps(sig, sort_keys=True),
            p=plans,
            z=labels,
            elapsed=speed,
            checks=checks,
            peak=torch.cuda.max_memory_allocated(),
            world=a.world,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["extra", "forced", "single"])
    parser.add_argument("rank", type=int)
    parser.add_argument("world", type=int)
    main(parser.parse_args())
