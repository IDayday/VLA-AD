"""Evaluate locked H1-H4 with paired noise, saving the requests before the generator call."""

from pathlib import Path
import argparse
import json
import os
from unittest.mock import patch
import numpy as np
import torch
from choice import calculate, METHODS
from evaluate_matched import panels
from export_bridge import checkpoint, file_sha
from curve import read, route, rng
from intent_model import create
from solo import load_readouts, solve
import test_panel as panel


def observed(a, x, members, cut):
    stack = []

    def save(_, v):
        stack.append(v[0].detach())

    layer = a.action_head.route
    with (
        layer.register_forward_pre_hook(save),
        layer[-1].register_forward_pre_hook(save),
    ):
        p = route(a, x).softmax(1)
    assert len(stack) == 2
    u = torch.cat([*stack, p], 1).float().cpu()
    assert u.shape == (1, 1760)
    values = [
        torch.stack([m(((u - mean) / sd).clip(-6, 6)) for m, mean, sd in group])
        .mean(0)
        .numpy()
        for group in members
    ]
    z, margin, bad, _ = calculate(*values, p.cpu().numpy(), cut)
    return (
        [int(z[n][0]) for n in ("D0", "FullFP", *METHODS)],
        np.stack(values)[:, 0],
        float(margin[0]),
        bad[0],
    )


def refs(e, idx, ids):
    w = panel.BASE / "value-study"
    if idx == 0:
        with np.load(w / str(e) / "extended/fresh.npz") as d:
            s = np.flatnonzero((d["parts"][:, 1] == 2) & (d["parts"][:, 2] == 0))
            np.testing.assert_array_equal(d["parts"][s, 0], ids)
            j = d["names"].tolist().index("FullFP")
            return d["choices"][j, s], d["plans"][j, s]
    with np.load(w / "transfer" / str(e) / "large/FullFP/D0.npz") as d:
        np.testing.assert_array_equal(d["ids"], ids)
        return d["z"], d["p"]


@torch.inference_mode()
def generate(root, rank, world, e=50):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    heads = root / "heads"
    proof = json.loads(
        (panel.HIGH / "matched" / str(e) / "verified.json").read_bytes()
    )["full"]
    meta = json.loads((heads / "fit.json").read_bytes())
    ck, sha = checkpoint("D0", e)
    assert sha == proof["archive"] and proof["frozen"] == meta["generator"]
    model = create("D0", "stage2")
    obj = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(
        {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()}, strict=True
    )
    del obj
    model.cuda().eval()
    models = [
        load_readouts(src, proof["frozen"])
        for src in (panel.BASE / "route-value" / str(e) / "full", heads)
    ]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    cached = np.load(heads / "routes.npz")
    for idx, d in enumerate(panels(e)):
        seq = np.arange(rank, len(d["ids"]), world)
        ids = d["ids"][seq]
        path = root / "plans" / f"p{idx}-{rank}.npz"
        if path.exists():
            with np.load(path) as v:
                assert (
                    v["code"] == file_sha(Path(__file__))
                    and v["sha"] == sha
                    and v["world"] == world
                )
                np.testing.assert_array_equal(ids, v["ids"])
            continue
        ref, previous = refs(e, idx, d["ids"])
        routeinfo = []
        plans = []
        errors = []
        for j in seq:
            i = d["ids"][j]
            t = str(tokens[i])
            x = read(i, t)
            req, raw, gap, bad = observed(model, x, models, meta["threshold"]["cutoff"])
            assert req[:2] == [d["z"][j, 0], ref[j]]
            if idx == 0:
                k = np.searchsorted(cached["ids"], i)
                assert cached["ids"][k] == i
                assert req[2:] == [cached[tag][k] for tag in METHODS]
            routeinfo.append((req, raw, gap, bad))
            group = []
            for z in req[2:]:
                cell = []
                for key in d["keys"]:
                    eps = torch.as_tensor(
                        rng(t, key, "value-eval").standard_normal((6, 1, 8, 3)),
                        device="cuda",
                        dtype=torch.float32,
                    )
                    cell.append(solve(model, x, eps, z))
                group.append(cell)
                if z == req[0]:
                    errors.append(float(abs(np.stack(cell) - d["p"][j, 0]).max()))
                if z == req[1]:
                    errors.append(float(abs(np.stack(cell) - previous[j]).max()))
            plans.append(group)
        assert errors and max(errors) < 0.0002 and np.isfinite(plans).all()
        z, raw, gap, bad = zip(*routeinfo)
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                ids=ids,
                seq=seq,
                world=world,
                keys=d["keys"],
                z=z,
                raw=raw,
                gap=gap,
                bad=bad,
                p=plans,
                sha=sha,
                err=max(errors),
                checks=len(errors),
                code=file_sha(Path(__file__)),
                choice=file_sha(Path(__file__).with_name("choice.py")),
                heads=file_sha(heads / "fit.json"),
            )
        path.with_suffix(".tmp").replace(path)
        print(idx, rank, len(ids), len(errors), max(errors), flush=True)


def reference(root, name, e):
    a = panels(e)[0]
    with (
        patch.object(panel, "design", lambda: (a["ids"], None)),
        patch.object(panel, "KEYS", tuple(a["keys"])),
    ):
        panel.generate(root / "plans", name, e)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("rank", type=int)
    a.add_argument("--world", type=int, default=8)
    a.add_argument("--epoch", type=int, default=50)
    v = a.parse_args()
    (v.root / "plans").mkdir(exist_ok=True)
    if v.rank < 0:
        reference(v.root, {-1: "IL", -2: "A"}[v.rank], v.epoch)
    else:
        assert v.rank < v.world
        generate(v.root, v.rank, v.world, v.epoch)
