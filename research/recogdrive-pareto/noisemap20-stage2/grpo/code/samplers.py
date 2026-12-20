"""Measure the deployment/training sampling gap at frozen weights, with paired innovations."""
import os
import time
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from export_bridge import cohort, checkpoint, file_sha

P1 = Path(os.environ["P1"])
HR = Path(os.environ["QROOT"])
NAMES = ("A", "B", "D0", "VR", "FullFP", "High")
CELLS = ("deploy", "floor", "clip", "both")


def source(name, epoch):
    if name == "VR":
        path = P1 / "value-study" / str(epoch) / "fit-2048/fit-R.ckpt"
        return path, file_sha(path)
    return checkpoint("D0" if name == "FullFP" else name, epoch)


def draw(a, x, tok, heads, verify):
    import torch
    import curve
    from intent_grpo import mark, choose
    from solo import decide

    h = a.action_head
    z = choose(a, x)
    if heads:
        base, pick, _ = decide(a, x, heads, True)
        assert int(z.item()) == base
        z = torch.full_like(z, pick)
    n = 16

    def expand(x):
        return x.expand(n, *x.shape[1:])

    shared = curve.rng(tok, 1931, "fixed-request-samplers").standard_normal(
        (6, n, 8, 3), dtype=np.float32
    )
    sig = hashlib.sha256(shared.tobytes()).hexdigest()
    e = torch.from_numpy(shared).cuda()
    ai = curve.inputs({k: expand(v) for k, v in x.items()})
    if z is not None:
        ai = mark(ai, z.expand(n))
    out = []
    for floor, clip in [(0.0001, 1), (0.04, 1), (0.0001, 5), (0.04, 5)]:
        stream = iter(e[1:].unbind(0))
        with patch.object(
            torch, "randn_like", side_effect=lambda value: next(stream).clone()
        ) as f, patch.object(h, "eval_min_sampling_denoising_std", floor), patch.object(
            h, "eval_randn_clip_value", clip
        ):
            p = h.get_action(
                expand(x["last_hidden_state"]), ai, init_actions=e[0].clone()
            ).pred_traj
        assert f.call_count == 5 and p.shape == (16, 8, 3)
        out.append(p)
    if verify:
        stream = iter(e[1:].unbind(0))
        with patch.object(
            torch, "randn_like", side_effect=lambda value: next(stream).clone()
        ) as f:
            chain, ref = h.sample_chain(
                expand(x["last_hidden_state"]),
                ai.his_traj,
                ai.status_feature,
                init_actions=e[0].clone(),
                action_input=ai,
            )
        torch.testing.assert_close(ref, out[-1], atol=2e-5, rtol=1e-5)
        assert f.call_count == 5 and chain.shape == (n, 6, 8, 3)
        err = float((ref - out[-1]).abs().max())
    else:
        err = -1.0
    return (
        torch.stack(out).cpu().numpy(),
        (-1 if z is None else int(z.item())),
        sig,
        err,
    )


def generate(args):
    import torch, curve
    from solo import load_readouts
    from intent_grpo import build
    from extract import device, write

    name = args.name
    src, sha = source(name, args.epoch)
    device()
    ck = build(src, name if name in ("A", "B") else "D0", {})[0].cuda().eval()
    heads = None
    if name == "FullFP":
        proof = json.loads(
            (HR / "matched" / str(args.epoch) / "verified.json").read_text()
        )["full"]
        assert sha == proof["archive"]
        heads = load_readouts(
            P1 / "route-value" / str(args.epoch) / "full", proof["frozen"]
        )
    dest = args.folder / (name + ".npz")
    assert not dest.exists()
    idx = cohort()
    tok = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    t0 = time.monotonic()
    rows = []
    with torch.inference_mode():
        for j, i in enumerate(idx):
            rows.append(
                draw(ck, curve.read(i, str(tok[i])), str(tok[i]), heads, j % 64 == 0)
            )
            if j % 96 == 95:
                print(name, j + 1, round(time.monotonic() - t0, 1), flush=True)
    p, z, sig, err = map(np.stack, zip(*rows))
    assert np.isfinite(p).all() and len(np.unique(sig)) == len(idx)
    write(
        dest,
        ids=idx,
        z=z,
        sig=sig,
        p=p,
        epoch=args.epoch,
        sha=sha,
        cells=CELLS,
        err=err,
        code=file_sha(Path(__file__)),
        wall=time.monotonic() - t0,
    )


def execute(job):
    from label import execute

    idx, p = job
    return execute((idx, p.reshape(-1, 8, 3))).reshape(len(NAMES), 4, 16, 9)


def score(args):
    import multiprocessing as mp
    from score_curve import replay

    ids = cohort()
    p, z = [], []
    sig = None
    hashes = {}
    for name in NAMES:
        path = args.folder / (name + ".npz")
        hashes[name] = file_sha(path)
        with np.load(path) as a:
            np.testing.assert_array_equal(a["ids"], ids)
            assert a["epoch"] == args.epoch and tuple(a["cells"]) == CELLS
            assert a["sha"] == source(name, args.epoch)[1]
            assert a["code"] == file_sha(Path(__file__)) and (a["err"] >= 0).sum() == 6
            if p:
                np.testing.assert_array_equal(a["sig"], sig)
            sig = a["sig"]
            p.append(a["p"])
            z.append(a["z"])
    out = args.folder / "score.npz"
    assert not out.exists()
    p = np.stack(p, 1)
    assert p.shape == (384, 6, 4, 16, 8, 3)
    with mp.get_context("fork").Pool(args.workers, initializer=replay.init) as pool:
        results = list(pool.imap(execute, zip(ids, p), chunksize=2))
    values = np.stack(results)
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            ids=ids,
            names=NAMES,
            cells=CELLS,
            sig=sig,
            z=np.stack(z, 1),
            epoch=args.epoch,
            score=values,
        )
    out.with_suffix(".tmp").replace(out)
    (args.folder / "inputs.json").write_text(
        json.dumps(dict(**hashes, score=file_sha(out)), indent=2) + "\n"
    )
    print("checked", values.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=NAMES + ("score",))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    (score if args.name == "score" else generate)(args)
