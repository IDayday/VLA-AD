"""Paired evaluation of selector choices. One trajectory per policy, frame and noise key."""
import argparse
import json
import os
import multiprocessing as mp
from pathlib import Path
import numpy as np
from test_panel import design, KEYS as SECOND
from one import KEYS as FIRST
from export_bridge import checkpoint, file_sha

BASE = Path(os.environ["P1"])
QROOT = Path(os.environ["QROOT"])
NAMED = ["D0", "B", "VR", "FullFP", "MatchFloor", "MatchOnly"]


def panels(e):
    w = BASE / "value-study"
    r = w / str(e) / "fresh/fresh.npz"
    with np.load(r) as a:
        parts = a["parts"]
        s = np.flatnonzero((parts[:, 1] == 2) & (parts[:, 2] == 0))
        assert len(s) == 256 and tuple(a["keys"]) == tuple(FIRST)
        names = a["names"].tolist()
        col = [names.index(k) for k in NAMED[:3]]
        x = dict(
            ids=parts[s, 0],
            keys=np.asarray(FIRST),
            z=a["choices"][col][:, s].T,
            p=a["plans"][col][:, s].transpose(1, 0, 2, 3, 4),
        )
    y = dict(ids=design()[0], keys=np.asarray(SECOND))
    rows = []
    for model in NAMED[:3]:
        with np.load(w / "transfer" / str(e) / (model + ".npz")) as a:
            assert (
                a["epoch"] == e
                and np.array_equal(a["ids"], y["ids"])
                and tuple(a["keys"]) == tuple(SECOND)
            )
            rows.append((a["z"], a["p"]))
    y["z"], y["p"] = (np.stack(v, 1) for v in zip(*rows))
    g = np.load(BASE / "design/group.npy")
    split = np.load(BASE / "design/split.npy")
    assert not set(g[x["ids"]]) & set(g[y["ids"]])
    for d, n in zip((x, y), (13, 31)):
        assert (split[d["ids"]] == 1).all() and len(set(g[d["ids"]])) == n
        assert not set(g[split == 0]) & set(g[d["ids"]])
        assert np.all(d["z"][:, 1] == -1)
    return x, y


def generate(args):
    import torch
    from curve import read, rng, route
    from solo import load_readouts, solve
    from intent_model import create
    from matched import rules
    from progress import choose

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = panels(args.epoch)
    proofs = json.loads(
        (QROOT / "matched" / str(args.epoch) / "verified.json").read_text()
    )["full"]
    ck, sha = checkpoint("D0", args.epoch)
    assert sha == proofs["archive"]
    model = create("D0", "stage2")
    saved = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(
        {k.removeprefix("agent."): v for k, v in saved.items()}, strict=True
    )
    del saved
    model.cuda().eval()
    prior = load_readouts(
        BASE / "route-value" / str(args.epoch) / "full", proofs["frozen"]
    )
    new = load_readouts(args.work, proofs["frozen"])
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    with torch.inference_mode():
        for panel, d in enumerate(rows):
            dest = args.work / f"panel{panel}-{args.rank}.npz"
            assert not dest.exists()
            seq = np.arange(args.rank, len(d["ids"]), args.world)
            choices, plans = [], []
            errors = []
            for j in seq:
                i = d["ids"][j]
                token = str(tokens[i])
                x = read(i, token)
                parts = []

                def save(_, v):
                    parts.append(v[0])

                layer = model.action_head.route
                with layer.register_forward_pre_hook(save), layer[
                    -1
                ].register_forward_pre_hook(save):
                    p = route(model, x).softmax(1)
                obs = torch.cat([*parts, p], 1).float().cpu()
                assert obs.shape == (1, 1760)
                pi = p.cpu().numpy()

                def pred(heads):
                    return (
                        torch.stack(
                            [f(((obs - m) / s).clip(-6.0, 6.0)) for f, m, s in heads]
                        )
                        .mean(0)
                        .numpy()
                    )

                b, floor, only = rules(pred(new), pi)[0].tolist()
                assert b == d["z"][j, 0]
                req = [int(choose(pred(prior), pi)[0]), floor, only]
                choices.append(req)
                pool = []
                for z in req:
                    traj = []
                    for k in d["keys"]:
                        e = torch.as_tensor(
                            rng(token, k, "value-eval").standard_normal((6, 1, 8, 3)),
                            dtype=torch.float32,
                            device="cuda",
                        )
                        traj.append(solve(model, x, e, z))
                    if z == b:
                        errors.append(
                            float(np.max(np.abs(np.stack(traj) - d["p"][j, 0])))
                        )
                    pool.append(traj)
                plans.append(pool)
            assert errors and max(errors) < 2.0e-4
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(
                    f,
                    seq=seq,
                    p=plans,
                    z=choices,
                    ids=d["ids"][seq],
                    err=max(errors),
                    sha=sha,
                    world=args.world,
                    code=file_sha(Path(__file__)),
                    epoch=args.epoch,
                    keys=d["keys"],
                )
            dest.with_suffix(".tmp").replace(dest)
            print(panel, len(seq), len(errors), max(errors), flush=True)


def score(args):
    from label import execute, replay

    models = panels(args.epoch)
    sha = checkpoint("D0", args.epoch)[1]
    for panel, d in enumerate(models):
        group = []
        for rank in range(args.world):
            with np.load(args.work / f"panel{panel}-{rank}.npz") as a:
                seq = np.arange(rank, len(d["ids"]), args.world)
                assert (
                    a["world"] == args.world
                    and a["sha"] == sha
                    and a["epoch"] == args.epoch
                )
                assert a["code"] == file_sha(Path(__file__))
                np.testing.assert_array_equal(a["seq"], seq)
                np.testing.assert_array_equal(d["ids"][seq], a["ids"])
                np.testing.assert_array_equal(d["keys"], a["keys"])
                group.append((seq, a["z"], a["p"]))
        seq, z, p = map(np.concatenate, zip(*group))
        idx = np.argsort(seq)
        z = np.concatenate([d["z"], z[idx]], axis=1)
        p = np.concatenate([d["p"], p[idx]], axis=1)
        n, k = len(seq), len(d["keys"])
        assert p.shape == (n, len(NAMED), k, 8, 3) and np.isfinite(p).all()
        # Two distinct choices with the same request must have identical outcomes under the same generator.
        for j in range(len(NAMED)):
            if j == 1:
                continue
            same = z[:, 0] == z[:, j]
            np.testing.assert_allclose(p[same, 0], p[same, j], atol=2e-4, rtol=1e-5)
        if panel == 1:
            old = (
                BASE
                / "value-study"
                / "transfer"
                / str(args.epoch)
                / "large"
                / "FullFP"
                / "D0.npz"
            )
            if old.exists():
                with np.load(old) as a:
                    np.testing.assert_array_equal(z[:, 3], a["z"])
                    np.testing.assert_allclose(p[:, 3], a["p"], atol=2e-4, rtol=1e-5)
        with mp.get_context("fork").Pool(args.workers, initializer=replay.init) as pool:
            out = list(
                pool.imap(execute, zip(d["ids"], p.reshape(n, -1, 8, 3)), chunksize=3)
            )
        s = np.stack(out).reshape(n, len(NAMED), k, 9)
        assert np.isfinite(s).all()
        file = args.work / f"scored-{panel}.npz"
        with file.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                score=s,
                z=z,
                ids=d["ids"],
                keys=d["keys"],
                names=NAMED,
                epoch=args.epoch,
                sha=sha,
            )
        file.with_suffix(".tmp").replace(file)
        print(panel, n, z.shape, s.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "score"])
    parser.add_argument("work", type=Path)
    parser.add_argument("epoch", type=int)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--world", type=int, default=8)
    parser.add_argument("--workers", type=int, default=24)
    a = parser.parse_args()
    (generate if a.mode == "generate" else score)(a)
