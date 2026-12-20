"""New-key one-request replay. A shared uniform and one Gaussian stream per frame."""

import argparse
from pathlib import Path
import hashlib
import json
import time
from unittest.mock import patch
import numpy as np
import torch
from held_contrasts import policy, summary, METRICS, MODELS, ROOT
from train_pairs import checkpoint, get_x, curve, rows, create, request, oracle, job

KEY = 382919


def design(bank):
    with np.load(bank / "D0" / "scored.npz") as q:
        idx = np.argsort(q["idx"])
        ix = idx[q["fold"][idx] == 2]
        ids, prior = q["idx"][ix], q["pi"][ix]
        assert KEY not in q["keys"]
    split = np.load(ROOT / "design/split.npy")
    g = np.load(ROOT / "design/group.npy")
    assert len(set(ids)) == len(ids) == 256 and (split[ids] == 1).all()
    gs, inv = np.unique(g[ids], return_inverse=True)
    assert len(gs) == 13 and not set(gs) & set(g[split == 0])
    uu = []
    tapes = []
    for i in ids:
        r = curve.rng(str(rows[i]["token"]), KEY, "learning-one")
        uu.append(r.random())
        tapes.append(r.standard_normal((6, 8, 3), dtype=np.float32))
    return ids, prior, inv, np.array(uu), np.stack(tapes)


def choices(root, m, n, pi, u):
    p = policy(root, m, n, pi).transpose(2, 0, 1, 3)
    # Solving via CDF preserves the target categorical distribution.
    c = np.cumsum(p, -1)
    c[..., -1] = 1
    z = (c <= u[:, None, None, None]).sum(-1)
    x = np.stack([z, p.argmax(-1)], 1)
    assert x.shape == (len(u), 2, 3, 4) and (x < 8).all()
    return x


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def deploy(root, bank, m, n, workers, epoch):
    t = time.monotonic()
    ids, pi, g, u, tapes = design(bank)
    z = np.stack([choices(root, m, k, pi, u) for k in [0, n]], axis=1)
    assert np.all(z[:, 0] == z[:, 0, :, :1, :1])
    file = root / f"direct-{m}-{n}.npz"
    assert not file.exists()
    ck, digest = checkpoint(m, epoch)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pool = oracle(ids, workers)
    try:
        model = create(m, "stage2")
        obj = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(
            {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()},
            strict=True,
        )
        del obj
        model.cuda().eval()
        todo = []
        picked = []
        with torch.no_grad():
            for j, i in enumerate(ids):
                x = get_x(i)
                if m == "D0":
                    np.testing.assert_allclose(
                        curve.route(model, x).softmax(1)[0].cpu().numpy(),
                        pi[j],
                        atol=3e-5,
                        rtol=1.0e-4,
                    )
                # Only requests actually selected for this frame are generated.
                # Reuse outcomes for identical (frame, request, noise) triples.
                req, ix = np.unique(z[j].reshape(-1), return_inverse=True)
                num = len(req)

                def expand(v):
                    return v.expand(num, *v.shape[1:])

                noise = torch.tensor(tapes[j], device="cuda")
                e = noise[0].expand(num, -1, -1).clone()
                draws = iter(noise[1:].unbind(0))
                with (
                    request(torch.tensor(req, dtype=torch.long, device="cuda")),
                    patch.object(
                        torch,
                        "randn_like",
                        side_effect=lambda v: next(draws).expand_as(v).clone(),
                    ) as gen,
                ):
                    check = model.action_head.get_action(
                        expand(x["last_hidden_state"]),
                        curve.inputs({k: expand(v) for k, v in x.items()}),
                        init_actions=e,
                    )
                    assert gen.call_count == 5
                pts = check.pred_traj.cpu().numpy()
                assert np.isfinite(pts).all() and pts.shape == (num, 8, 3)
                todo.append((ix, pool.apply_async(job, ((j, pts),))))
                picked.append(pts)
        metrics = []
        for ix, h in todo:
            tab, _ = h.get()
            metrics.append(tab[ix].reshape(z.shape[1:] + (-1,)))
        a = np.stack(metrics)
        assert a.shape == z.shape + (9,) and np.isfinite(a).all()
        np.testing.assert_array_equal(
            a[..., 7], (a[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
        )
        with file.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                ids=ids,
                pi=pi,
                uniform=u,
                tape=tapes,
                groups=g,
                z=z,
                values=a,
                unique=np.concatenate(picked),
                ckpt=digest,
                elapsed=time.monotonic() - t,
            )
        file.with_suffix(".tmp").replace(file)
        print(m, n, sum(map(len, picked)), round(time.monotonic() - t, 2))
    finally:
        pool.close()
        pool.join()


def collect(root, bank, n, epoch):
    ids, pi, g, u, tapes = design(bank)
    both = []
    trace = {}
    for m in MODELS:
        file = root / f"direct-{m}-{n}.npz"
        with np.load(file) as r:
            for k, v in {
                "ids": ids,
                "pi": pi,
                "groups": g,
                "uniform": u,
                "tape": tapes,
            }.items():
                np.testing.assert_array_equal(v, r[k])
            z = r["z"]
            for i, k in enumerate([0, n]):
                np.testing.assert_array_equal(choices(root, m, k, pi, u), z[:, i])
            a = r["values"]
            f = a[..., 7]
            np.testing.assert_array_equal(
                f, (a[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
            )
            same = z == a[..., 8]
            v, nc, ep = [a[..., k] for k in (0, 1, 3)]
            tab = np.stack(
                [f * v, v, f, nc, same * f, same * f * ep, f * (v >= 0.9), ep, same], -1
            )
            logs = np.stack([tab[g == i].mean(0) for i in range(13)], -2)
            assert logs.shape == (2, 2, 3, 4, 13, len(METRICS))
            both.append(logs.swapaxes(2, 3))
            assert str(r["ckpt"]) == checkpoint(m, epoch)[1]
            trace[m] = dict(
                generator=str(r["ckpt"]),
                calls=len(r["unique"]),
                seconds=float(r["elapsed"]),
                plans=sha(r["unique"]),
                requests=sha(z),
                values=sha(a),
            )
    result = summary(np.stack(both, 1), [0, n], 13, 256, [KEY])
    # Only endpoints are evaluated on the independent stream.
    del result["contrasts"]["area"]
    result.update(trace=trace, tape=sha(tapes), uniform=sha(u))
    (root / f"direct-{n}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for tag, vs in result["contrasts"]["end"].items():
        print(tag, {k: np.round(v["R"], 3).tolist() for k, v in vs["balanced"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("mode", choices=["D0", "neg", "join"])
    p.add_argument("--limit", type=int, default=1600)
    p.add_argument("--epoch", type=int, default=50)
    p.add_argument("--workers", type=int, default=9)
    args = p.parse_args()
    if args.mode == "join":
        collect(args.train, args.bank, args.limit, args.epoch)
    else:
        deploy(args.train, args.bank, args.mode, args.limit, args.workers, args.epoch)
