"""Collect teacher queries only on the fixed training split. Capture route inputs on held rows without scoring them."""
from pathlib import Path
import argparse, hashlib, time, json, os
import numpy as np
import torch
from curve import cohort, create, read, run, route, D, P1

KEYS = [631107, 631117, 631127]
N = 8192
SEED = 416019
qroot = Path(os.environ["QROOT"])


def sample():
    tokens, parts = cohort()
    split = np.load(D / "split.npy")
    g = np.load(D / "group.npy")
    vals = np.array([i for i, f, t in parts], int)
    base = np.flatnonzero(split == 0)
    assert len(base) == 85109 and len(vals) == 512
    selected = np.random.default_rng(SEED).choice(base, N, replace=False)
    assert len(set(selected) & set(vals)) == 0
    assert not set(g[selected]) & set(g[vals]) and np.all(split[vals] == 1)
    assert (
        Path(os.environ["FEATURE_LOCAL"]) / "complete"
    ).read_text() == hashlib.sha256(tokens.tobytes()).hexdigest()
    return tokens, selected, vals


def checkpoint(tag, epoch):
    base = P1 if tag == "full" else qroot
    ck = base / "formal/D0-19" / f"epoch{epoch}.ckpt"
    proof = json.loads((qroot / "matched" / str(epoch) / "verified.json").read_text())[
        tag
    ]
    assert proof["step"] == 665 * epoch and proof["tensors"] == 562
    with ck.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    assert h.hexdigest() == proof["frozen"]
    a = create("D0", "stage2")
    obj = torch.load(ck, weights_only=False, map_location="cpu")
    a.load_state_dict(
        {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()}, strict=True
    )
    a.cuda().eval()
    return a, h.hexdigest()


def write(dst, **data):
    tmp = dst.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(dst)


def device():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.inference_mode()
def generate(args):
    device()
    tokens, train, held = sample()
    if args.test:
        train = train[:16]
        held = held[:16]
    paths = {k: args.out / f"{k}-{args.rank}.npz" for k in ["held", "train"]}
    args.out.mkdir(exist_ok=True, parents=True)
    agent, sha = checkpoint(args.model, args.epoch)
    cache = []

    def capture(_, v):
        cache.append(v[0].detach())

    layer = agent.action_head.route
    hooks = [
        layer.register_forward_pre_hook(capture),
        layer[-1].register_forward_pre_hook(capture),
    ]
    for part, items in [("held", held), ("train", train)]:
        t0 = time.monotonic()
        dst = paths[part]
        rows = items[args.rank :: args.world]
        if dst.exists():
            with np.load(dst) as r:
                assert r["sha"].item() == sha and np.array_equal(rows, r["row"])
            continue
        result = []
        for j, i in enumerate(rows):
            t = str(tokens[i])
            x = read(i, t)
            cache.clear()
            if part == "train":
                plans, p = run(agent, x, t, KEYS, 0, j == 0)
                assert plans.shape == (25, 8, 3)
            else:
                p = route(agent, x).softmax(1)[0].cpu().numpy()
            assert (
                len(cache) == 2
                and cache[0].shape == (1, 1560)
                and cache[1].shape == (1, 192)
            )
            observation = torch.cat(cache, 1).cpu().float().numpy()[0]
            entry = dict(x=observation, pi=p)
            if part == "train":
                entry["plans"] = plans
            result.append(entry)
            if j % 128 == 127:
                print(part, j + 1, round(time.monotonic() - t0, 2), flush=True)
        doc = {k: np.stack([item[k] for item in result]) for k in result[0]}
        assert all(np.isfinite(v).all() for v in doc.values())
        write(dst, row=rows, sha=sha, keys=np.array(KEYS), **doc)
        print(
            "done",
            part,
            len(rows),
            round(time.monotonic() - t0, 2),
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
    for h in hooks:
        h.remove()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("model", choices=["full", "high"])
    ap.add_argument("epoch", type=int)
    ap.add_argument("rank", type=int)
    ap.add_argument("world", type=int)
    ap.add_argument("--test", action="store_true")
    generate(ap.parse_args())
