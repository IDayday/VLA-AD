"""Policy-gradient experiment. Post-update diagnostics have no write access to policies."""

import hashlib
import json
import sys

import numpy as np
from budget import (
    Oracle,
    arms,
    base,
    eye,
    optimize,
    root,
    src,
    steps,
    test,
)
from replay import ci_fn, metrics


def features(split, ids):
    rows = []
    xs = []
    ps = []
    for j in range(16):
        with np.load(src / "full" / f"{split}-{j}.npz") as d:
            rows.append(d["row"])
            xs.append(d["x"][:, 1536:])
            ps.append(d["pi"])
    rows = np.concatenate(rows)
    ix = rows.argsort()[np.searchsorted(np.sort(rows), ids)]
    np.testing.assert_array_equal(rows[ix], ids)
    pi = np.concatenate(ps)[ix].astype(float)
    assert np.all(pi > 0)
    return np.c_[np.concatenate(xs)[ix], pi], pi / pi.sum(1, keepdims=True)


def contrasts(ci, a, b):
    return ci({k: v - b[k] for k, v in a.items()})


def evaluate(w, x, p, y, logs, ci):
    n = len(y)
    ans = []
    series = []
    for par in w:
        route = (np.log(p) + x @ par).argmax(1)
        e = y[np.arange(n), :, route]
        if not ans:
            good = e[..., 0] >= 0.9
            native = route
        a = metrics(e, route[:, None])
        a.update(
            changed=route[:, None] != native[:, None],
            low60=e[..., 0] < 0.6,
            lost90=good & (e[..., 0] < 0.9),
            gain90=(~good) & (e[..., 0] >= 0.9),
            severe=(e[..., 0] < 0.6) & (y[..., 0].max(2) >= 0.9),
        )
        a = {k: v.mean(1, dtype=float) for k, v in a.items()}
        ans.append(a)
        series.append(a["S"])
    curve = ci({str(i * 512): s for i, s in zip(steps, series)})
    final = ans[-1]
    final["avgS"] = (np.stack(series)[1:] + np.stack(series)[:-1]).mean(0) / 2
    final["gain"] = series[-1] - series[0]
    final["area_gain"] = final["avgS"] - series[0]
    # Conditional preservation is a ratio, separate from unconditional lost90.
    return final, dict(
        curve=curve,
        levels=ci(final),
        retained90=1 - ci(final)["lost90"][0] / ci({"g": good})["g"][0],
    )


def diagnose(hist, rewards, x, held):
    # Computed only after all updates. Average over the discrete training table.
    pi, q, r, keys, z, rew, weight, grad = [
        hist[k] for k in ("pi", "q", "r", "keys", "z", "reward", "weight", "grad")
    ]
    n = len(pi)
    i = np.arange(n)
    means = rewards.mean(1)
    exact = pi * (means - (means * pi).sum(1, keepdims=True))

    def norm(a):
        return float(np.sqrt((a**2).sum()))

    def cos(a, b):
        return float((a * b).sum() / max(norm(a) * norm(b), 1e-20))

    def batch_grad(delta):
        return (
            np.einsum(
                "bni,bnj->bij", x.reshape(-1, 32, x.shape[1]), delta.reshape(-1, 32, 8)
            )
            / 32
        )

    g1, g2 = map(batch_grad, (grad, exact))
    normx = (x**2).sum(1)
    mse = (normx * ((grad - exact) ** 2).sum(1)).mean()
    visited = eye[z].sum(1) > 0
    # Sort with the hidden half of the environmental draws and score on the other half.
    # Visit membership uses no current-frame outcomes.
    split_scores = []
    for a, b in [(slice(0, 8), slice(8, 16)), (slice(8, 16), slice(0, 8))]:
        fit = rewards[:, a].mean(1)
        val = rewards[:, b].mean(1)
        best = fit.argmax(1)
        picked = np.where(visited, fit, -np.inf).argmax(1)
        split_scores.append(val[i, best] - val[i, picked])
    counts = eye[z].sum(1)
    rec = np.where(
        visited, (eye[z] * rew[..., None]).sum(1) / counts.clip(min=1), -np.inf
    ).argmax(1)
    oracle = means.argmax(1)
    seen = np.where(visited, means, -np.inf).argmax(1)
    all_q = held[i, oracle]
    seen_q = held[i, seen]
    rec_q = held[i, rec]
    return dict(
        unvisited_loss=float((all_q - seen_q).mean() * 100),
        identification_loss=float((seen_q - rec_q).mean() * 100),
        total_loss=float((all_q - rec_q).mean() * 100),
        distinct=float(visited.sum(1).mean()),
        matched_reference_cosine=cos(g1, g2),
        batch_cosine_mean=float(np.mean([cos(a, b) for a, b in zip(g1, g2)])),
        mean_sq_error=float(mse),
        mean_sq_reference=float((normx * (exact**2).sum(1)).mean()),
        batch_mse=float(((g1 - g2) ** 2).sum((1, 2)).mean()),
        weight_p99_max=[float(v) for v in np.percentile(weight, [99, 100])],
        allocation_entropy=float(-(q * np.log(q.clip(1e-300))).sum(1).mean()),
        missed_value_crossfit=float(np.mean(split_scores) * 100),
        hit_best=float(visited[i, means.argmax(1)].mean()),
        min_q=float(q[q > 0].min()),
    )


def conditional_variance(hist, rewards, x, shared):
    p = hist["pi"]
    q = hist["q"]
    r = hist["r"]
    rows = np.arange(len(p))
    ref = rewards[rows, :, r][:, :, None]
    diff = rewards - ref
    mean = diff.mean(1)
    m2 = (diff**2).mean(1) if shared else mean**2 + rewards.var(1) + ref.var(1)
    exact = p * (mean - (p * mean).sum(1, keepdims=True))
    a = p**2 * (1 - 2 * p + (p**2).sum(1, keepdims=True)) * m2
    trace = (
        np.divide(a, q, out=np.zeros_like(a), where=q > 0).sum(1) - (exact**2).sum(1)
    ) / 8
    assert trace.min() > -1e-10
    return float((trace * (x**2).sum(1)).mean())


def run(model, signal):
    folder = root / (model + "-" + signal)
    folder.mkdir(exist_ok=False)
    d = dict(np.load(root / f"{model}.npz"))
    ids = d["row"]
    expected = np.random.default_rng(416019).choice(
        np.flatnonzero(np.load(base / "split.npy") == 0), 8192, replace=False
    )[:2048]
    np.testing.assert_array_equal(ids, expected)
    f = dict(np.load(src / "pool" / model / "scored.npz"))
    assert f["sha"] == d["sha"] and len(f["row"]) == 384
    assert not set(d["keys"]) & set(f["keys"])
    group = np.load(base / "group.npy")
    val = f["row"][128:]
    logs = group[val]
    assert not set(group[ids]) & set(logs)
    x, p = features("train", ids)
    vx, vp = features("held", val)
    if model == "D0":
        np.testing.assert_allclose(d["pi"], p, atol=1e-5)
        np.testing.assert_allclose(f["pi"][128:], vp, atol=1e-5)
    mu = x.mean(0)
    sd = x.std(0).clip(min=0.01)

    def transform(a):
        return np.c_[
            np.clip((a - mu) / sd, -4, 4) / np.sqrt(x.shape[1]), np.ones(len(a))
        ]

    vx = transform(vx)
    x = transform(x)
    reward = d["y"][..., 0].astype(float)
    if signal == "R":
        reward *= d["y"][..., 7]
    results = {}
    heads = {}
    bank = {}
    for arm in arms:
        for shared in [True, False] if arm in arms[3:] else [True]:
            name = arm if shared else arm + "_ind"
            oracle = Oracle(reward)
            weights, hist = optimize(arm, x, p, oracle, shared)
            assert np.array_equal(
                hist["reward"],
                reward[np.arange(len(ids))[:, None], hist["keys"], hist["z"]],
            )
            file = folder / (name + ".npz")
            np.savez(file, row=ids, weights=weights, mean=mu, sd=sd, **hist)
            bank[name] = (weights, hist, shared)
            results[name] = dict(
                sha=hashlib.sha256(file.read_bytes()).hexdigest(),
                feedback=int(oracle.spent.sum()),
            )
    # Distinct original training keys 631107, 631117, 631127, post hoc only.
    with np.load(src / ("full" if model == "D0" else "neg") / "labels.npz") as old:
        ix = np.argsort(old["row"])[np.searchsorted(np.sort(old["row"]), ids)]
        np.testing.assert_array_equal(old["row"][ix], ids)
        check = old["score"][ix, :24].reshape(len(ids), 3, 8, 9)
        held = (check[..., 0] * (check[..., 7] if signal == "R" else 1)).mean(1)
    ci = ci_fn(logs)
    y = f["y"][128:, 32:]
    for name, (weights, hist, shared) in bank.items():
        final, stats = evaluate(weights, vx, vp, y, logs, ci)
        stats["diagnostics"] = diagnose(hist, reward, x, held)
        if name.split("_")[0] in arms[3:]:
            stats["diagnostics"]["paired_estimator_trace"] = conditional_variance(
                hist, reward, x, shared
            )
            uniform = {**hist, "q": (1 - eye[hist["r"]]) / 7}
            stats["diagnostics"]["uniform_same_policy_trace"] = conditional_variance(
                uniform, reward, x, shared
            )
        results[name].update(stats)
        heads[name] = final
        print(
            model,
            signal,
            name,
            *(round(stats["levels"][k][0], 3) for k in ["S", "gain", "area_gain", "F"]),
            flush=True,
        )
    init, _ = evaluate(
        np.zeros((1, x.shape[1], 8)).repeat(len(steps), 0), vx, vp, y, logs, ci
    )
    heads["start"] = init
    edges = {
        (k, v)
        for k in results
        for v in ["start", "iid", "top3", "balanced", "P1", "P2", "P3", "temp"]
        if k != v
    }
    edges.update((k, k + "_ind") for k in arms[3:])
    report = dict(
        generator=d["sha"].item(),
        train=len(ids),
        train_logs=len(set(group[ids])),
        seed=19,
        eval_frames=len(val),
        eval_logs=len(set(logs)),
        eval_keys=f["keys"][32:].tolist(),
        data_sha=hashlib.sha256((root / f"{model}.npz").read_bytes()).hexdigest(),
        keys=d["keys"].tolist(),
        start=ci(init),
        arms=results,
        paired={
            a + " minus " + b: contrasts(ci, heads[a], heads[b])
            for a, b in sorted(edges)
        },
    )
    with (folder / "result.json").open("x") as fo:
        json.dump(report, fo, indent=1, allow_nan=False)


if __name__ == "__main__":
    test()
    run(sys.argv[1], sys.argv[2])
