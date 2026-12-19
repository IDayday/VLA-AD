"""Common-noise control, independent-prefix coverage and one autonomous output."""
import os, sys, argparse, json, hashlib, time, contextlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature
from intent_model import create, request, route

P1 = Path(os.environ["P1"])
NAV = Path(os.environ["NAV8"])
D = P1 / "design"


def cohort():
    token = np.load(NAV / "tokens.npy")
    logs = np.load(D / "group.npy")
    hist = np.load(NAV / "split.npy")
    val = np.load(D / "split.npy") == 1
    assert not set(logs[val]) & set(logs[~val])
    truth = np.load(D / "gt_label.npy")
    # Fixed random frame samples. Independent natural and disjoint enriched samples.
    parts = []
    for f, limit in [(1, 128), (2, 256)]:
        eligible = np.flatnonzero((hist == f) & val)
        assert len(eligible) > limit
        rng = np.random.default_rng(109 + f)
        natural = rng.choice(eligible, size=limit, replace=False)
        turned = np.setdiff1d(eligible[np.isin(truth[eligible], [5, 7])], natural)
        turn = rng.choice(turned, size=min(64, len(turned)), replace=False)
        parts.extend([(i, f, 0) for i in natural] + [(i, f, 1) for i in turn])
    return token, parts


def read(i, t):
    loc = Path(os.environ["FEATURE_LOCAL"])
    if (loc / "complete").exists():
        n = 103288
        vision = np.memmap(
            loc / "vision.dat", mode="c", dtype=np.uint16, shape=(n, 2800, 1536)
        )
        state = np.memmap(loc / "small.dat", mode="c", dtype="float32", shape=(n, 24))
        small = torch.from_numpy(state[i])
        f = dict(
            last_hidden_state=torch.from_numpy(vision[i]).view(torch.bfloat16),
            history_trajectory=small[:12].reshape(4, 3),
            status_feature=small[16:],
            high_command_one_hot=small[12:16],
        )
    else:
        x = torch.load(
            Path(os.environ["TRAIN_FEATURES"]) / t[:2] / (t + ".pt"),
            map_location="cpu",
            weights_only=True,
        )
        assert x["token"] == t
        f = x["features"]
    result = {
        k: v.unsqueeze(0).float().cuda()
        for k, v in f.items()
        if isinstance(v, torch.Tensor)
    }
    result["valid_len"] = torch.tensor(
        [result["last_hidden_state"].size(1)], device="cuda"
    )
    return result


def rng(t, key, purpose):
    return np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(f"{purpose}-{key}-{t}".encode()).digest()[:8], "little"
        )
    )


def inputs(x):
    return BatchFeature(
        data=dict(
            his_traj=x["history_trajectory"].flatten(1),
            history_trajectory=x["history_trajectory"],
            status_feature=x["status_feature"],
            high_command_one_hot=x["high_command_one_hot"],
        )
    )


def run(a, x, t, keys, limit, check):
    h = a.action_head
    ctx = h._prepare_dit_context(
        x["last_hidden_state"], inputs(x), training=False, allow_target_tokens=False
    )
    cond = hasattr(h, "route")
    pi = route(a, x).softmax(1)[0].cpu().numpy() if cond else np.ones(8) / 8
    z = []
    noise = []
    for key in keys:
        u = rng(t, key, "control").standard_normal((6, 1, 8, 3))
        z.extend(range(8))
        noise.append(np.repeat(u, 8, 1))
    u = rng(t, 43 if keys == [43] else 91, "solo").standard_normal((6, 1, 8, 3))
    z.append(int(np.argmax(pi)))
    noise.append(u)
    if limit:
        u = rng(t, 18, "coverage").standard_normal((6, limit, 8, 3))
        z.extend(rng(t, 18, "route").choice(8, size=limit, p=pi / pi.sum()))
        noise.append(u)
        if cond:
            z.extend(np.arange(limit) % 8)
            noise.append(u)
    z = torch.as_tensor(z, dtype=torch.long, device="cuda")
    eps = torch.as_tensor(np.concatenate(noise, 1), device="cuda", dtype=torch.float32)
    plans = []
    for start in range(0, len(z), 32):
        labels = z[start : start + 32]
        n = len(labels)

        def expand(v):
            return v.expand(n, *v.shape[1:])

        c = {
            k: expand(v) if torch.is_tensor(v) and v.ndim and v.shape[0] == 1 else v
            for k, v in ctx.items()
        }
        ai = inputs({k: expand(v) for k, v in x.items()})
        e = eps[:, start : start + n]

        def solve(use_cache):
            draws = iter(e[1:].unbind(0))
            with request(labels if cond else None), patch.object(
                torch, "randn_like", side_effect=lambda value: next(draws).clone()
            ) as hook:
                with (
                    patch.object(h, "_prepare_dit_context", return_value=c)
                    if use_cache
                    else contextlib.nullcontext()
                ):
                    p = h.get_action(
                        expand(x["last_hidden_state"]), ai, init_actions=e[0].clone()
                    ).pred_traj
                assert hook.call_count == 5
            return p

        p = solve(True)
        if check and start == 0:
            ref = solve(False)
            torch.testing.assert_close(p, ref, atol=2e-4, rtol=1e-4)
        plans.append(p)
    p = torch.cat(plans).cpu().numpy()
    if not cond:
        for k in range(len(keys)):
            q = p[k * 8 : k * 8 + 8]
            np.testing.assert_allclose(q, np.repeat(q[:1], 8, axis=0), atol=1.0e-4)
    assert np.isfinite(p).all()
    return p, pi


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rank", type=int)
    ap.add_argument("world", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    tokens, parts = cohort()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for spec in args.models:
        name, arm, ck = spec.split(":")
        dest = args.out / name
        dest.mkdir(exist_ok=True, parents=True)
        target = dest / f"{args.rank}.npz"
        if target.exists():
            continue
        a = create(arm, "il" if ck == "il" else "stage2")
        if ck != "il":
            obj = torch.load(ck, weights_only=False, map_location="cpu")
            a.load_state_dict(
                {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()},
                strict=True,
            )
            del obj
        a.cuda().eval()
        result = []
        start = time.monotonic()
        for k, (i, fold, turn) in enumerate(parts[args.rank :: args.world]):
            t = str(tokens[i])
            x = read(i, t)
            p, pi = run(a, x, t, [43] if fold == 1 else [91, 137], args.limit, k == 0)
            if fold == 1:
                p = np.concatenate([p[:8], p[:8], p[8:]])
            result.append((i, fold, turn, p, pi))
        print(name, len(result), round(time.monotonic() - start, 2), flush=True)
        with target.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                **dict(
                    zip(["row", "fold", "turn", "p", "pi"], map(np.stack, zip(*result)))
                ),
                limit=args.limit,
            )
        target.with_suffix(".tmp").replace(target)
        del a


if __name__ == "__main__":
    main()
