"""Direct factorial deployments, fixed paired controls and two 64-proposal protocols."""

from pathlib import Path
from unittest.mock import patch
import argparse
import json
import os
import time
import numpy as np
import torch
from generator_table import sha, digest
from export_bridge import checkpoint
import curve
from solo import solve
from intent_model import create, route
from freeze import ROUTES, random_requests


def policy(src, arm, e):
    base, parent = checkpoint("D0", 50)
    before = torch.load(base, weights_only=False, map_location="cpu")["state_dict"]
    if e == 50:
        assert arm == "G50"
        state = before
        stamp = parent
    else:
        assert arm in ("G0", "G1", "G2") and e in (55, 60)
        file = src / "g19/train" / arm / f"epoch{e}.ckpt"
        meta = json.loads(file.with_suffix(".json").read_text())
        stamp = sha(file)
        assert stamp == meta["sha"]
        data = torch.load(file, weights_only=False, map_location="cpu")
        assert data["global_step"] == e * 665 and data["epoch"] == e - 1
        assert data["version"]["source"] == parent and data["version"]["arm"] == arm
        state = data["state_dict"]
        assert state.keys() == before.keys() and len(state) == 562
        fixed = {k for k in state if k.startswith("agent.action_head.route.")}
        assert len(fixed) == 6 and all(torch.equal(state[k], before[k]) for k in fixed)
    model = create("D0", "stage2")
    model.load_state_dict(
        {k.removeprefix("agent."): v for k, v in state.items()}, strict=True
    )
    return model.cuda().eval(), stamp


class Cached:
    def __init__(self, p):
        self.p = p

    def softmax(self, dim):
        assert dim == 1
        return torch.from_numpy(self.p[None])


def common(model, x, t, pi, keys, req, check):
    # Use the original probability vector, so sampling never depends on refitted readouts.
    raw = route(model, x).softmax(1).cpu().numpy()[0]
    np.testing.assert_allclose(pi, raw, atol=1e-6, rtol=0)
    with patch.object(curve, "route", return_value=Cached(pi)):
        pool, used = curve.run(model, x, t, [91, 137], 64, check)
    np.testing.assert_array_equal(used, pi)
    factual = np.stack(
        [
            [
                solve(
                    model,
                    x,
                    torch.as_tensor(
                        curve.rng(t, k, "value-eval").standard_normal((6, 1, 8, 3)),
                        device="cuda",
                        dtype=torch.float32,
                    ),
                    int(z),
                )
                for k in keys
            ]
            for z in req
        ]
    )
    return pool, factual


def read_panel(src, j):
    f = src / "frozen" / f"panel-{j}.npz"
    info = json.loads((src / "frozen/index.json").read_bytes())[j]
    assert sha(f) == info["frozen"]
    with np.load(f) as v:
        a = dict(v)
    assert a["routes"].tolist() == ROUTES and len(a["ids"]) == [256, 992][j]
    assert (
        digest(a["route"]) == info["request"]
        and digest(a["control"]) == info["control"]
    )
    return a


@torch.inference_mode()
def generate(src, arm, e, rank, world, probe):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    model, sig = policy(src, arm, e)
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    dest = src / "g19" / ("eval-probe" if probe else "eval") / str(e) / arm
    dest.mkdir(exist_ok=True, parents=True)
    for j in (0, 1):
        target = dest / f"part-{j}-{rank}.npz"
        a = read_panel(src, j)
        ix = np.arange(rank, 16 if probe else len(a["ids"]), world)
        if target.exists():
            with np.load(target) as old:
                assert (
                    old["weights"] == sig
                    and old["code"] == sha(__file__)
                    and old["world"] == world
                )
                np.testing.assert_array_equal(old["ids"], a["ids"][ix])
            continue
        start = time.monotonic()
        controls = []
        single = []
        for i in ix:
            row = a["ids"][i]
            t = str(tokens[row])
            pi = a["pi"][i]
            np.testing.assert_array_equal(
                random_requests(t, pi), a["control"][i, 17:81]
            )
            assert a["route"][i, 0] == pi.argmax() == a["control"][i, 16]
            c, d = common(
                model, curve.read(row, t), t, pi, a["keys"], a["route"][i], not controls
            )
            controls.append(c)
            single.append(d)
        assert np.isfinite(controls).all() and np.isfinite(single).all()
        if e == 50:
            with np.load(src / f"outcomes-{j}.npz") as ref:
                cols = [ref["names"].tolist().index(name) for name in ROUTES]
                np.testing.assert_allclose(
                    ref["p"][ix][:, cols], single, atol=2e-4, rtol=0
                )
        with target.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                ids=a["ids"][ix],
                p=controls,
                direct=single,
                index=ix,
                world=world,
                weights=sig,
                code=sha(__file__),
                control=digest(a["control"][ix]),
                route=digest(a["route"][ix]),
            )
        target.with_suffix(".tmp").replace(target)
        print(arm, e, j, rank, len(ix), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("arm")
    p.add_argument("e", type=int)
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    p.add_argument("--probe", action="store_true")
    generate(**vars(p.parse_args()))
