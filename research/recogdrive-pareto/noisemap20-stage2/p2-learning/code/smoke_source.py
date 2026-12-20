"""Bootstrapped execution features and fresh latent tapes. All scoring follows generation."""
import argparse
import contextlib
import hashlib
import json
import lzma
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from route import ARMS, SEEDS, CHECKS, draw, batches, update
from router_lab import context
from export_bridge import checkpoint, file_sha
from intent_model import create, request
from sharing import expanded, apply, cross, Replay, fixed_rope
import sharing
import curve
from score_curve import replay, _relative, _passed, classify, rows


ROOT = Path(os.environ["P1"])
CACHE = []


def inputs(epoch):
    # Use pre-action route features only. No plans, rewards or downstream choices are loaded.
    p = ROOT / "route-value" / str(epoch) / "full"
    ix = []
    pred = []
    for rank in range(16):
        with np.load(p / f"train-{rank}.npz") as a:
            ix.append(a["row"])
            pred.append(a["pi"])
    around = np.concatenate(ix)
    order = np.argsort(around)
    assert len(around) == 8192 and len(set(around)) == 8192
    selected = order[
        np.random.default_rng(230719).choice(len(order), 570, replace=False)
    ]
    ids = around[selected]
    prob = np.concatenate(pred)[selected].astype(float)
    np.testing.assert_allclose(prob.sum(-1), 1, atol=2e-6)
    g = np.load(ROOT / "design/group.npy")
    split = np.load(ROOT / "design/split.npy")
    assert (split[ids] == 0).all() and not set(g[ids]) & set(g[split == 1])
    return ids, prob


def fetch(i):
    return lzma.decompress(replay.retry(lambda: replay.metric(rows[i]).read_bytes()))


def job(item):
    idx, plans = item
    raw = CACHE[idx]
    assert not torch.cuda.is_initialized()
    replay.count += 1
    check = replay.count <= 2 or replay.count % 256 == 0
    if replay.fast:
        try:
            with patch.object(
                replay.PDMDrivableMap, "points_in_polygons", replay.nearby
            ):
                m, w, c = replay.sim(raw, plans, True)
            if check:
                exact, ref, _ = replay.sim(raw, plans, False)
                if not (np.array_equal(m, exact) and np.array_equal(w, ref)):
                    raise ValueError("reference replay mismatch")
        except Exception:
            replay.fast = False
    if not replay.fast:
        m, w, c = replay.sim(raw, plans, False)
    assert np.isfinite(m).all()
    e = c.ego_state.rear_axle
    y = classify(_relative(w, [e.x, e.y, e.heading]))
    return np.column_stack([m, _passed(m), y]), [check and replay.fast, not replay.fast]


def oracle(ids, workers):
    global CACHE
    assert not torch.cuda.is_initialized()
    with ThreadPoolExecutor(max_workers=5) as pull:
        CACHE = list(pull.map(fetch, ids))
    return mp.get_context("fork").Pool(workers, initializer=replay.init)


def index(rows):
    return hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()


def randomize(w, x, b, seed, j):
    d = draw(w, x, b, seed, j)
    add = np.stack(
        [
            np.random.default_rng([1892791, seed, j, k]).standard_normal(
                (len(x), 16, 5, 8, 3), dtype=np.float32
            )
            for k in range(4)
        ]
    )
    log_extra = -0.5 * (
        np.square(add.astype(float)).sum((-3, -2, -1)) + 120 * np.log(2 * np.pi)
    )
    for k in ["log_target", "log_marginal", "log_behavior"]:
        d[k] += log_extra
    d["innov"] = add
    return d


def flatten(y):
    return np.swapaxes(y, 0, 1).reshape((y.shape[1], 64) + y.shape[3:])


@contextlib.contextmanager
def enable(h):
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(type(h.model.rotary_embedder), "forward", fixed_rope)
        )
        for layer in h.model.transformer_blocks[1::2]:
            a = layer.attn
            stack.enter_context(patch.object(a, "forward", cross.__get__(a)))
        rep = Replay(h.model)
        stack.enter_context(patch.object(h.model, "forward", rep))
        yield rep


def get_x(idx):
    return curve.read(int(idx), str(rows[idx]["token"]))


def encode(a, ids, prob):
    chunks = []
    top = 0.0
    for i in range(0, len(ids), 12):
        xs = [get_x(j) for j in ids[i : i + 12]]
        feats = {k: torch.cat([d[k] for d in xs], dim=0) for k in xs[0]}
        c = sharing.context(a.action_head, feats)
        chunks.append(c)
        if prob is not None:
            pi = curve.route(a, feats).softmax(1).cpu().numpy()
            want = prob[i : i + len(xs)]
            np.testing.assert_allclose(pi, want, atol=3e-5, rtol=1.0e-4)
            top = max(top, float(np.max(np.abs(pi - want))))
    return tuple(torch.cat(v) for v in zip(*chunks)), top


def solve(h, features, ix, d):
    n = len(ix)
    c = expanded(tuple(v.index_select(0, ix) for v in features), 64)
    z = torch.as_tensor(flatten(d["z"]), device="cuda", dtype=torch.long).reshape(-1)
    eps = torch.as_tensor(flatten(d["eps"]), device="cuda").reshape(-1, 8, 3)
    u = torch.as_tensor(flatten(d["innov"]), device="cuda").reshape(-1, 5, 8, 3)
    state = eps
    with request(z):
        for k in range(5):
            t = h.ddim_t[k].expand(len(z)).contiguous()
            step = torch.full_like(t, k)
            mean, std = apply(h, c, state, t, step)
            state = mean + std.clamp_min(0.0001) * u[:, k].clamp(-1, 1)
        end = state.clamp(-1, 1)
    points = h.denorm_odo(end).reshape(n, 64, 8, 3)
    return points.cpu().numpy(), state.view(n, 64, 8, 3).cpu().numpy()


def reference(a, ids, ix, d, p):
    # Must run outside the shared-context patch.
    row = 0
    subset = np.array([0, 19, 37, 61])
    x = get_x(ids[ix[row]])
    n = len(subset)
    z = torch.as_tensor(flatten(d["z"])[row, subset], device="cuda", dtype=torch.long)
    e = torch.as_tensor(flatten(d["eps"])[row, subset], device="cuda")
    draws = iter(
        torch.as_tensor(flatten(d["innov"])[row, subset], device="cuda").unbind(1)
    )

    def expand(v):
        return v.expand(n, *v.shape[1:])

    with request(z), patch.object(
        torch, "randn_like", side_effect=lambda v: next(draws).clone()
    ) as g:
        check = a.action_head.get_action(
            expand(x["last_hidden_state"]),
            curve.inputs({k: expand(v) for k, v in x.items()}),
            init_actions=e,
        )
        assert g.call_count == 5
    error = np.abs(p[row, subset] - check.pred_traj.cpu().numpy())
    assert error.max() < 1.0e-3, error.max()
    return float(error.max())


def save(dest, records):
    file = dest.with_suffix(".tmp")
    with file.open("wb") as f:
        np.savez(f, **{k: np.stack([r[k] for r in records]) for k in records[0]})
    file.replace(dest)


def train(args):
    t = time.monotonic()
    name, seed = args.name, args.seed
    out = args.root / name / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    ids, pi = inputs(args.epoch)
    x, b = context(dict(pi=pi))
    seq = batches(seed, len(ids))
    ck, sha = checkpoint(name, args.epoch)
    record = dict(
        name=name,
        seed=seed,
        arms=ARMS,
        generator=sha,
        epoch=args.epoch,
        schedule=index(seq),
        observations=index(pi),
        ids=index(ids),
        G=16,
        N=16,
        baseline=0.7,
        rate=0.1,
        code=file_sha(Path(__file__)),
        protocol=file_sha(Path(__file__).with_name("protocol.md")),
    )
    cfg = out / "config.json"
    if cfg.exists():
        assert json.loads(cfg.read_text()) == json.loads(json.dumps(record))
    else:
        cfg.write_text(json.dumps(record, indent=2) + "\n")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pool = oracle(ids, args.workers)
    assert Path(os.environ["FEATURE_LOCAL"]).joinpath("complete").is_file()
    model = create(name, "stage2")
    obj = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(
        {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()}, strict=True
    )
    del obj
    a = model.cuda().eval()
    h = a.action_head
    w = np.zeros((4, 17, 8))
    with torch.no_grad():
        c, route_error = encode(a, ids, pi if name == "D0" else None)
        print(
            name,
            seed,
            "ready",
            round(time.monotonic() - t, 2),
            c[0].shape,
            route_error,
            flush=True,
        )
        for low in range(0, args.steps, 25):
            high = min(low + 25, args.steps)
            f = out / f"step-{high:04}.npz"
            side = f.with_suffix(".json")
            if side.exists():
                info = json.loads(side.read_text())
                assert info["sha"] == file_sha(f)
                with np.load(f) as r:
                    np.testing.assert_array_equal(r["idx"], seq[low:high])
                    np.testing.assert_array_equal(r["before"][0], w)
                    w = r["after"][-1]
                continue
            assert not f.exists()
            cases = []
            validation = []
            t0 = time.monotonic()
            with enable(h) as func:
                for it in range(low, high):
                    j = it + 1
                    idx = seq[it]
                    d = randomize(w, x[idx], b[idx], seed, j)
                    t1 = time.monotonic()
                    p, end = solve(h, c, torch.as_tensor(idx, device="cuda"), d)
                    t2 = time.monotonic()
                    ans, checks = zip(*pool.map(job, zip(idx, p), chunksize=1))
                    table = np.stack(ans).reshape(16, 4, 16, 9).swapaxes(0, 1)
                    t3 = time.monotonic()
                    grad, after = update(x[idx], b[idx], w, d, table)
                    cases.append(
                        dict(
                            **d,
                            idx=idx,
                            before=w,
                            after=after,
                            step=j,
                            grad=grad,
                            table=table,
                            plans=p,
                            preclip=end,
                            checks=checks,
                            timing=[t2 - t1, t3 - t2],
                        )
                    )
                    if j in (1, *CHECKS) or j == high:
                        validation.append((j, idx, d, p))
                    w = after
                    if j == 1 or j % 25 == 0:
                        print(
                            j,
                            round(time.monotonic() - t0, 2),
                            round(t2 - t1, 3),
                            round(t3 - t2, 3),
                            flush=True,
                        )
            checks = [[j, reference(a, ids, idx, d, p)] for j, idx, d, p in validation]
            save(f, cases)
            proof = dict(
                first=low + 1,
                last=high,
                sha=file_sha(f),
                checks=checks,
                replays=func.used,
                seconds=time.monotonic() - t0,
                compared=int(np.array([q["checks"] for q in cases])[..., 0].sum()),
                fallback=int(np.array([q["checks"] for q in cases])[..., 1].sum()),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                route_error=route_error,
            )
            tmp = side.with_suffix(".proof")
            tmp.write_text(json.dumps(proof, indent=2) + "\n")
            tmp.replace(side)
    pool.close()
    pool.join()
    print("done", name, seed, args.steps, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("D0", "neg"))
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert 0 < args.steps <= 1600 and (args.steps % 25 == 0 or args.steps <= 3)
    train(args)
