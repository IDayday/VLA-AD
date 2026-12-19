"""Generate and score one action under each pre-specified held-out policy."""
import argparse, os, time
from pathlib import Path
import numpy as np
import torch
from held_policy import (
    BASE,
    KEYS,
    CHECKS,
    ARMS,
    SEEDS,
    ROUTES,
    actions,
    weights,
    get_prob,
    split_check,
    sha,
    write_json,
    load_json,
)
import frozen
import route
import conditional
import held_policy
import noise_policy
from service import Replay


@torch.inference_mode()
def evaluate(model, w, h, fold, run, dest, workers, reset):
    start = time.monotonic()
    history = dest / (fold + ".json")
    file = dest / (fold + ".npz")
    sources = {
        f.name: sha(f)
        for f in [
            run / "config.json",
            Path(__file__),
            Path(held_policy.__file__),
            Path(conditional.__file__),
            Path(noise_policy.__file__),
            BASE / (fold + ".npz"),
        ]
    }
    import hashlib

    sources["weights"] = hashlib.sha256(w.tobytes()).hexdigest()
    sources["noise_weights"] = hashlib.sha256(h.tobytes()).hexdigest()
    sources["mode"] = "reset" if reset else "learned"
    if history.exists():
        m = load_json(history)
        assert m["sources"] == sources and m["file"] == sha(file)
        return
    assert not file.exists()
    rows = frozen.tokens(fold)
    ctx = frozen.load(fold)
    x, b = route.prepare(ctx)
    n = len(rows)
    prob = get_prob(w, x, b)
    z, u, eps = actions(rows, prob)
    k = np.prod(z.shape[1:])
    assert k == 144 and len(x) == n
    latent = conditional.noise(x, h * 0 if reset else h, z, eps)
    if reset:
        assert np.all(latent == eps[:, None, None, None])
    single_tests = []
    plans = np.empty((*z.shape, 8, 3), np.float32)
    raw = plans.reshape(n, k, 8, 3)
    # Policies run independently: the model always receives exactly one candidate.
    # The 144 independent policy calls at this frame form the batch dimension.
    with Replay(fold, workers) as evaluator:
        for i in range(n):
            feats = {
                key: t[i : i + 1].expand(k, *t.shape[1:]).contiguous()
                for key, t in ctx.items()
            }
            codes = z[i].reshape(k, 1)
            noise = latent[i].reshape(k, 1, 8, 3)
            raw[i] = frozen.generate(model, feats, codes, noise)[:, 0]
            if i % 32 == 0 or i == n - 1:
                j = (37 * i + 13) % k
                single = frozen.generate(
                    model,
                    {a: t[i : i + 1] for a, t in ctx.items()},
                    codes[j : j + 1],
                    noise[j : j + 1],
                )[0, 0]
                diff = float(np.abs(single - raw[i, j]).max())
                single_tests.append(diff)
                assert diff < 0.001
        assert np.isfinite(plans).all()
        compute = time.monotonic() - start
        print(fold, "plans", n, k, compute, flush=True)
        scmeta = evaluator.ready()
        seen, checks = [], []
        for startrow in range(0, n, workers * 4):
            ix = np.arange(startrow, min(n, startrow + workers * 4))
            m, c = evaluator(ix, raw[ix])
            seen.append(m)
            checks.append(c)
        scores = np.concatenate(seen).reshape(*z.shape, 9)
        check = np.concatenate(checks)
        ref = scores.reshape(n, k, 9)
        verify_ix = np.arange(0, n, 16)
        slot = (verify_ix * 7 + 25) % k
        m, c = evaluator(verify_ix, raw[verify_ix, slot, None])
        compare = ref[verify_ix, slot]
        np.testing.assert_allclose(m[:, 0], compare, atol=1.0e-6, rtol=1.0e-6)
        np.testing.assert_array_equal(m[:, 0, 7:], compare[:, 7:])
        extra_error = float(np.abs(m[:, 0] - compare).max())
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(
        scores[..., 7], np.all(scores[..., [1, 2, 4, 5, 6]] >= 0.999999, -1)
    )
    # Detect policy or device leakage where input class and noise are identical.
    delta = np.zeros(3)
    for i in range(n):
        group = np.unique(
            np.column_stack(
                [z[i].reshape(k), np.arange(k) % 2, latent[i].reshape(k, -1)]
            ),
            axis=0,
            return_inverse=True,
        )[1].ravel()
        for g in np.unique(group):
            y = ref[i, group == g]
            p = raw[i, group == g]
            delta = np.maximum(
                delta,
                [
                    np.ptp(p, axis=0).max(),
                    np.ptp(y[:, :7], axis=0).max(),
                    np.ptp(y[:, 7:], axis=0).max(),
                ],
            )
    assert delta[0] < 0.001 and delta[1] < 1.0e-5 and delta[2] == 0, delta
    frozen.write(
        file,
        dict(
            x=x,
            b=b,
            prob=prob,
            z=z,
            u=u,
            eps=eps,
            h=h,
            latent=latent,
            w=w,
            plan=plans,
            score=scores,
            check=check,
            scalar=c,
        ),
    )
    info = dict(
        file=sha(file),
        sources=sources,
        fold=fold,
        keys=KEYS,
        seeds=SEEDS,
        arms=ARMS,
        steps=CHECKS,
        routes=ROUTES,
        frames=n,
        single_calls=int(z.size),
        replicate_extra=len(m),
        single_max_abs=max(single_tests),
        score_single_max_abs=extra_error,
        same_input_max_abs=delta.tolist(),
        checks=check[:, :4].sum(0).astype(int).tolist(),
        extra_checks=c[:, :4].sum(0).astype(int).tolist(),
        max_scalar_error=float(max(check[:, 4].max(), c[:, 4].max())),
        replay=scmeta,
        wall=time.monotonic() - start,
    )
    write_json(history, info)
    print(fold, info["wall"], delta, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("run", type=Path)
    arg.add_argument("dest", type=Path)
    arg.add_argument("--workers", type=int, default=7)
    arg.add_argument("--reset", action="store_true")
    args = arg.parse_args()
    torch.manual_seed(22817)
    args.dest.mkdir(parents=True, exist_ok=True)
    split_check()
    w = weights(args.run)
    h = conditional.tensors(args.run)
    model = frozen.load_model()
    for f in ["cal", "eval"]:
        evaluate(model, w, h, f, args.run, args.dest, args.workers, args.reset)
