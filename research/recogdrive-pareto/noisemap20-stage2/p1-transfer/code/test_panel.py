"""Extra validation logs and fixed class shift. No training and no oracle reranking."""
import argparse
import os
from pathlib import Path
import numpy as np
from swap_router import archive, digest, PINS

NAMES = (
    "D0",
    "D0hr",
    "D0freq",
    "D10",
    "D10hr",
    "D10freq",
    "High",
    "VR",
    "V",
    "B",
    "A",
    "IL",
)
KEYS = (829, 839)
BASE = Path(os.environ["P1"])
HIGH = Path(os.environ["QROOT"])


def design():
    first = BASE / "design"
    s = np.load(first / "split.npy")
    g = np.load(first / "group.npy")
    hist = np.load(Path(os.environ["NAV8"]) / "split.npy")
    with np.load(BASE / "curves/20/D0-19/private.npz") as d:
        old = np.unique(g[d["row"]])
    assert len(old) == 25
    eligible = (s == 1) & (hist == 0) & ~np.isin(g, old)
    labs, count = np.unique(g[eligible], return_counts=True)
    assert len(labs) == 31 and count.min() >= 32 and count.sum() == 10147
    assert not set(g[s == 0]) & set(labs)
    prng = np.random.default_rng(2381)
    ids = np.concatenate(
        [
            prng.choice(np.flatnonzero(eligible & (g == k)), 32, replace=False)
            for k in labs
        ]
    )
    assert len(np.unique(ids)) == 992 and (s[ids] == 1).all()
    return ids, g[ids]


def shift(epoch):
    full = BASE / "design"
    rows = np.flatnonzero(np.load(full / "split.npy") == 0)

    def q(path, weights):
        support = np.load(path / "support.npy")[rows]
        total = support.sum(1)
        assert not weights[total == 0].any()
        return (support / np.maximum(1, total)[:, None]).T @ (weights / weights.sum())

    f = q(full, np.ones(len(rows)))
    shifted = np.load(HIGH / "table/row.npy", mmap_mode="r")[:epoch]
    weights = np.bincount(shifted.reshape(-1), minlength=103288)[rows]
    assert len(rows) == 85109 and weights.sum() == epoch * len(rows)
    h = q(HIGH / "table", weights)
    np.testing.assert_allclose([f.sum(), h.sum()], 1.0)
    assert f.min() > 0 and h.min() > 0
    return f, h, np.log(h / f)


def generate(work, name, epoch):
    import torch
    import curve
    from intent_model import route, create, request
    from unittest.mock import patch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    src = BASE / "value-study" / str(epoch)
    arm = (
        "B"
        if name == "IL"
        else "D10"
        if name.startswith("D10")
        else name
        if name in ("B", "A")
        else "D0"
    )
    if name.endswith("hr"):
        path = src / (name + ".ckpt")
    elif name in ("VR", "V"):
        path = src / "fit-2048" / ("fit-" + ("R" if name == "VR" else "PDMS") + ".ckpt")
    elif name == "IL":
        path = Path(os.environ["IL_CKPT"])
    else:
        high = name == "High"
        with patch.dict(
            PINS,
            {
                "A": "6baeba05e741b980b3d0d173898c166587bb4b0a0361b0299484cb0df9a8a276",
                "B": "245eb7609dea215938e97ad21a6a4c2f99057d6e4acca5c6379f9cade0bd5063",
            },
        ):
            path, _ = archive(
                HIGH if high else BASE, "high" if high else arm, 19, epoch
            )
    sha = digest(path)
    a = create(arm, "il" if name == "IL" else "stage2")
    if name != "IL":
        obj = torch.load(path, weights_only=False, map_location="cpu")
        a.load_state_dict(
            {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()},
            strict=True,
        )
        del obj
    a.cuda().eval()
    ids, _ = design()
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    f, h, adj = shift(epoch)
    offset = torch.as_tensor(adj, dtype=torch.float32, device="cuda")
    zs = []
    plans = []
    raw = []
    with torch.inference_mode():
        for j, i in enumerate(ids):
            token = str(tokens[i])
            x = curve.read(i, token)
            z = None
            if hasattr(a.action_head, "route"):
                logits = route(a, x)[0]
                raw.append(logits.cpu().numpy())
                if name.endswith("freq"):
                    logits = logits + offset
                z = logits.argmax().view(1)
            zs.append(-1 if z is None else int(z.item()))
            points = []
            for k in KEYS:
                eps = torch.as_tensor(
                    curve.rng(token, k, "value-eval").standard_normal((6, 1, 8, 3)),
                    dtype=torch.float32,
                    device="cuda",
                )
                draws = iter(eps[1:].unbind(0))
                with request(z), patch.object(
                    torch, "randn_like", side_effect=lambda v: next(draws).clone()
                ) as hook:
                    p = a.action_head.get_action(
                        x["last_hidden_state"],
                        curve.inputs(x),
                        init_actions=eps[0].clone(),
                    ).pred_traj
                assert hook.call_count == 5 and p.shape == (1, 8, 3)
                points.append(p[0].cpu().numpy())
            plans.append(points)
            if (j + 1) % 128 == 0:
                print(name, j + 1, flush=True)
    assert np.isfinite(plans).all()
    dest = work / (name + ".npz")
    assert not dest.exists()
    with dest.with_suffix(".tmp").open("wb") as out:
        np.savez(
            out,
            epoch=epoch,
            ids=ids,
            z=zs,
            p=plans,
            keys=KEYS,
            name=name,
            sha=sha,
            raw=raw,
            offset=adj,
        )
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("name", choices=NAMES)
    ap.add_argument("epoch", type=int)
    args = ap.parse_args()
    generate(args.work, args.name, args.epoch)
