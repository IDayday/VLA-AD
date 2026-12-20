"""Fixed-checkpoint DDIM interventions on D10, before x0 clipping.
One set of innovations per key, shared by every arm and request.
"""

from pathlib import Path
from unittest.mock import patch
import argparse, time, json, os, sys
import numpy as np
import torch
from curve import cohort, inputs, read, route, rng, create, request

root = Path(os.environ["P1"])
steps = [80, 60, 40, 20, 0]
policy = {str(w): [w] * 5 for w in [0, 0.5, 1, 1.5, 2, 3]}
for t in steps:
    policy["only" + str(t)] = [float(x == t) for x in steps]
    policy["omit" + str(t)] = [float(x != t) for x in steps]


def run(a, x, token, fold, measure, chunk):
    h = a.action_head
    ctx = h._prepare_dit_context(
        x["last_hidden_state"], inputs(x), training=False, allow_target_tokens=False
    )
    pi = route(a, x).softmax(1)[0]
    keys = [43, 43] if fold == 1 else [91, 137]
    noise = [
        np.repeat(rng(token, k, "control").standard_normal((6, 1, 8, 3)), 8, 1)
        for k in keys
    ]
    noise.append(rng(token, keys[0], "solo").standard_normal((6, 1, 8, 3)))
    noise = torch.tensor(np.concatenate(noise, 1), device="cuda", dtype=torch.float32)
    z = torch.cat([torch.arange(8, device="cuda").repeat(2), pi.argmax().view(1)])

    # Use the original evaluation batch width for every intervention.
    # Preserve fold-1 positions, including the original location of the solo action.
    assert chunk == 1
    q = 9 if fold == 1 else 17
    if fold == 1:
        noise = torch.cat([noise[:, :8], noise[:, 16:]], 1)
        z = torch.cat([z[:8], z[16:]])
    extra = rng(token, 18, "coverage").standard_normal((6, 64, 8, 3))[:, : 32 - q]
    proba = pi.cpu().numpy()
    filler = rng(token, 18, "route").choice(8, size=64, p=proba / proba.sum())[: 32 - q]
    noise = torch.cat(
        [noise, torch.as_tensor(extra, device=noise.device, dtype=noise.dtype)], 1
    )
    z = torch.cat([z, torch.as_tensor(filler, device=z.device)])
    assert len(z) == 32 and noise.shape[1] == 32

    def generate(names):
        count = len(names)
        labels = z.repeat(count)
        n = len(labels)

        def expand(v):
            return v.expand(n, *v.shape[1:])

        c = {
            k: expand(v) if torch.is_tensor(v) and v.ndim and v.shape[0] == 1 else v
            for k, v in ctx.items()
        }
        ai = inputs({k: expand(v) for k, v in x.items()})
        eps = noise.repeat(1, count, 1, 1)
        weights = np.array([policy[name] for name in names])
        active = torch.as_tensor(
            weights, dtype=eps.dtype, device=eps.device
        ).repeat_interleave(len(z), dim=0)
        extra = np.flatnonzero((weights[:, 0] != 0) & (weights[:, 0] != 1))
        rows = torch.tensor(
            [j * len(z) + i for j in extra for i in range(len(z))],
            dtype=torch.long,
            device="cuda",
        )
        assert all(
            np.array_equal(extra, np.flatnonzero((v != 0) & (v != 1)))
            for v in weights.T
        )
        calls = []
        fwd = h.model.forward
        dec = h.action_decoder.forward

        def denoise(*args, **kw):
            assert not args
            i = len(calls)
            calls.append(kw["timesteps"][0])
            flags = torch.where(active[:, i] == 0, 8, labels)
            if len(extra):
                flags = torch.cat((flags, torch.full_like(rows, 8)))
                kw = {
                    k: torch.cat([v, v.index_select(0, rows)])
                    if torch.is_tensor(v) and v.ndim and v.shape[0] == n
                    else v
                    for k, v in kw.items()
                }
            with request(flags):
                return fwd(**kw)

        def combine(features):
            y = dec(features)
            if not len(extra):
                return y
            f = y[:n].clone()
            ref = y[n:]
            w = active.index_select(0, rows)[:, len(calls) - 1, None, None]
            f.index_copy_(0, rows, ref + w * (f.index_select(0, rows) - ref))
            return f

        randoms = iter(eps[1:].unbind(0))
        with (
            patch.object(h.model, "forward", side_effect=denoise),
            patch.object(h.action_decoder, "forward", side_effect=combine),
            patch.object(h, "_prepare_dit_context", return_value=c),
            patch.object(
                torch, "randn_like", side_effect=lambda v: next(randoms).clone()
            ) as hook,
        ):
            result = h.get_action(
                expand(x["last_hidden_state"]), ai, init_actions=eps[0].clone()
            ).pred_traj
            assert hook.call_count == 5 and len(calls) == 5
        assert torch.stack(calls).tolist() == steps
        result = result.reshape(count, 32, 8, 3)[:, :q]
        if q == 9:
            result = torch.cat([result[:, :8], result], dim=1)
        return result

    names = list(policy)
    out = torch.cat(
        [generate(names[j : j + chunk]) for j in range(0, len(names), chunk)]
    )
    timings = {}
    if measure:
        for name in ("0", "1", "1.5"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            single = generate([name])[0]
            torch.cuda.synchronize()
            timings[name] = [
                1000 * (time.perf_counter() - t),
                torch.cuda.max_memory_allocated(),
            ]
            torch.testing.assert_close(
                single, out[names.index(name)], atol=1.0e-3, rtol=2.0e-4
            )
    npout = out.cpu().numpy()
    assert np.isfinite(npout).all()
    for start in [0, 8]:
        assert np.max(abs(npout[0, start : start + 8] - npout[0, start])) < 0.0002
    return npout, timings


@torch.inference_mode()
def main(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a = create("D10", "stage2")
    ck = torch.load(
        root / f"formal/D10-19/epoch{args.epoch}.ckpt",
        map_location="cpu",
        weights_only=False,
    )
    a.load_state_dict(
        {k.removeprefix("agent."): v for k, v in ck["state_dict"].items()}, strict=True
    )
    del ck
    a.cuda().eval()
    tokens, s = cohort()
    refdir = root / f"curves/{args.epoch}/D10-19"
    refs = {}
    if (refdir / "15.npz").exists():
        for j in range(16):
            q = np.load(refdir / f"{j}.npz")
            refs.update(zip(q["row"], q["p"][:, :17]))
    args.out.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    for j in range(args.start, min(args.end, len(s)), args.stride):
        i, fold, turn = s[j]
        dest = args.out / f"{j}.npz"
        if dest.exists():
            continue
        tok = str(tokens[i])
        before = time.monotonic()
        x = read(i, tok)
        p, ms = run(a, x, tok, fold, j < 16, args.chunk)
        err = -1.0
        if i in refs:
            err = float(np.max(abs(p[list(policy).index("1")] - refs[i])))
            if err > 0.002:
                print("Check w1 parity", j, err, flush=True)
        with dest.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f, p=p, i=i, fold=fold, turn=turn, timing=json.dumps(ms), parity=err
            )
        dest.with_suffix(".tmp").replace(dest)
        if j < 6 or j % 16 == 0:
            print(
                j,
                round(time.monotonic() - before, 2),
                round(time.monotonic() - begin, 2),
                err,
                ms,
                flush=True,
            )
    print("done", time.monotonic() - begin, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("epoch", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=512)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=1)
    main(ap.parse_args())
