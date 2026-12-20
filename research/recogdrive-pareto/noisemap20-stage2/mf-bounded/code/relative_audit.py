"""Independent vectorized audit of immutable fresh-sampling blocks with no model optimization."""
import argparse, hashlib, os
from pathlib import Path
import numpy as np
from held_policy import BASE, sha, load_json, write_json, CHECKS, SEEDS, ARMS
from route import batches
from router_lab import context


def softmax(v):
    raw = np.exp(v - v.max(-1, keepdims=True))
    return raw / raw.sum(-1, keepdims=True)


def norm(a):
    return np.sqrt(np.square(a).sum((-2, -1)))


def cosine(a, b):
    d = norm(a) * norm(b)
    valid = (norm(a) > 1.0e-12) & (norm(b) > 1.0e-12)
    values = np.divide((a * b).sum((-2, -1)), d, out=np.zeros_like(d), where=valid)
    return np.clip(values, -1, 1), valid


def inputs():
    # CPU reconstruction is intentionally independent from the generator's device softmax.
    path = BASE / "train.npz"
    with np.load(path) as d:
        pi = softmax(d["logits"].astype(float))
    return context(dict(pi=pi))


def grad(x, p, k, weight):
    # Direct per-slot score function contraction. Do not call route.gradient.
    centered = k - p[..., None, :]
    term = np.sum(centered * weight[..., None], axis=3)
    return np.einsum("tnf,tanc->tafc", x, term) / (16 * 16)


def errmax(a, b, tol=1.0e-11):
    diff = float(np.max(np.abs(a - b)))
    assert np.isfinite(diff) and diff <= tol, (diff, tol)
    return diff


def reduce(stats):
    output = {}
    for k, v in stats.items():
        if k.endswith("_valid"):
            continue
        if k + "_valid" in stats:
            valid = stats[k + "_valid"]
            values = v[valid]
            output[k + "_undefined"] = int(np.sum(~valid))
            output[k + "_negative"] = (
                float(np.mean(values < 0)) if len(values) else None
            )
            output[k] = float(values.mean()) if len(values) else None
        else:
            output[k] = float(v.mean())
    return output


def read_seed(run, seed, limit=1600, kind="fixed"):
    assert limit in CHECKS[1:]
    folder = run / str(seed)
    config = load_json(run / "config.json")
    assert config["context"] == sha(BASE / "train.npz") and config["rate"] == 0.1
    assert list(ARMS) == config["arms"] and config["steps"] == 1600
    assert config["group"] == config["batch"] == 16
    stream = 802003 if kind == "fixed" else 802103
    assert config.get("stream", 802003) == stream
    assert (kind == "fixed" and config["baseline"] == 0.7) or (
        kind == "relative"
        and config["baseline"] == "within_group"
        and config["epsilon"] == 1e-4 and config["minimum"]==0.2
    )
    x, b = inputs()
    batches_ = batches(seed)
    prev = np.zeros((4, 17, 8))
    previous_gradient = np.zeros_like(prev)
    chunks = []
    files, checks, times = [], [], []
    t_gen = []
    seconds = []
    errors = {}
    sums = 0
    for last in range(25, limit + 1, 25):
        f = folder / f"b{last-24:04d}-{last:04d}.npz"
        meta = load_json(f.with_suffix(".json"))
        assert (
            meta["file"] == sha(f)
            and meta["seed"] == seed
            and meta["last"] == last
            and meta["first"] == last - 24
        )
        files.append(meta["file"])
        t_gen.extend(meta["generator_replay"])
        seconds.append(meta["seconds"])
        with np.load(f, allow_pickle=False) as raw:
            d = {key: raw[key] for key in raw.files}

        def check(name, u, v, tol=1.0e-11):
            errors[name] = max(errors.get(name, 0.0), errmax(u, v, tol))

        assert np.array_equal(d["idx"], batches_[last - 25 : last])
        assert np.array_equal(d["step"], np.arange(last - 24, last + 1))
        assert np.array_equal(d["before"][0], prev) and np.array_equal(
            d["before"][1:], d["after"][:-1]
        )
        assert np.isfinite(d["plan"]).all() and np.isfinite(d["score"]).all()
        assert d["plan"].shape == (25, 4, 16, 16, 8, 3) and d["score"].shape == (
            25,
            4,
            16,
            16,
            9,
        )
        prev = d["after"][-1]
        ix = d["idx"]
        xi = x[ix]

        def dist(w):
            return softmax(b[ix][:, None] + np.einsum("tnf,tafc->tanc", xi, w))

        p, q, z, s, w = [d[k] for k in ["p", "q", "z", "score", "iw"]]
        check("cpu_policy", dist(d["before"]), p, 3.0e-6)
        check("q_mixture", q[:, 2], p[:, 2] * 0.5 + 0.0625)
        check("q_balanced", q[:, 3], 0.125)
        check("q_target", q[:, :2], p[:, :2])
        assert np.all(p > 0) and np.all(q > 0)
        check("p_sums", p.sum(-1), 1.0)
        cdf = q.cumsum(-1)
        cdf[..., -1] = 1
        lo = np.pad(cdf[..., :-1], ((0, 0), (0, 0), (0, 0), (1, 0)))
        u = d["u"].copy()
        eps = d["eps"]
        for row, step in enumerate(d["step"]):
            for i in range(4):
                a = np.random.default_rng([stream, seed, int(step), i])
                assert np.array_equal(a.random((16, 16)), u[row, i])
                assert np.array_equal(
                    a.standard_normal((16, 16, 8, 3), dtype=np.float32), eps[row, i]
                )
        slot = np.arange(16)
        u[:, [1, 3]] = (u[:, [1, 3]] + slot) / 16
        assert np.array_equal((u[..., None] >= cdf[..., None, :]).sum(-1), z)
        choose = lambda a: np.take_along_axis(a, z, axis=-1)
        pz, qz = choose(p), choose(q)
        actual = qz.copy()
        spans = 16 * (
            np.minimum(choose(cdf), (slot + 1) / 16) - np.maximum(choose(lo), slot / 16)
        )
        actual[:, [1, 3]] = spans[:, [1, 3]]
        assert np.all(actual > 0)
        check("slot", actual, d["qslot"])
        check("importance", pz / qz, w)
        logxi = -0.5 * (
            np.square(eps.astype(float)).sum((-1, -2)) + 24 * np.log(2 * np.pi)
        )
        for k, r in zip(["target", "behavior", "marginal"], [pz, actual, qz]):
            check("log_" + k, np.log(r) + logxi, d["log_" + k])
        pdms = s[..., 0]
        ok = (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
        assert np.array_equal(ok, s[..., 7]) and np.isin(s[..., 8], np.arange(8)).all()
        gate = s[..., 1] * s[..., 2]
        check(
            "V1",
            pdms,
            gate * (5 * s[..., 3] + 5 * s[..., 4] + 2 * s[..., 5]) / 12.0,
            1e-6,
        )
        r = ok * pdms
        one = np.eye(8)[z]
        g = grad(xi, p, one, w * (r - 0.7))
        rel = grad(
            xi,
            p,
            one,
            w * (r - r.mean(-1, keepdims=True)) / (np.maximum(r.std(-1, keepdims=True),0.20) + 1.0e-4),
        )
        used = g if kind == "fixed" else rel
        other = rel if kind == "fixed" else g
        check("cpu_gradient", used, d["grad"], 1.0e-6)
        check("update", d["before"] + 0.1 * d["grad"], d["after"])
        end = dist(d["after"])
        start = dist(d["before"])
        same = np.ptp(r, axis=-1) <= 1.0e-12
        cosine_cf, valid_cf = cosine(d["grad"], other)
        cosine_prev, valid_prev = cosine(
            d["grad"], np.concatenate([previous_gradient[None], d["grad"][:-1]])
        )
        previous_gradient = d["grad"][-1]
        reached = (s[..., 8] == z) & (r >= 0.90)
        labels = np.eye(8, dtype=bool)[s[..., 8].astype(int)] & ok[..., None]
        support = (one.astype(bool) & reached[..., None]).any(-2)
        ratio = choose(end) / choose(start)
        if kind == "relative":
            advantage = (r - r.mean(-1, keepdims=True)) / (
                np.maximum(r.std(-1, keepdims=True),0.20) + 1.0e-4
            )
            check("stopped_advantage", d["advantage"], advantage)
            check("ratio", d["post_ratio"], ratio, 1e-6)
            assert np.all(np.isfinite(d["advantage"])) and np.all(d["post_ratio"] > 0)
            assert np.max(abs(d["advantage"].mean(-1))) < 1.0e-10
            assert (
                np.max(abs(d["advantage"][np.ptp(r, axis=-1) == 0]), initial=0)
                < 1.0e-10
            )
        stat = dict(
            updated_outside_20=((ratio < 0.8) | (ratio > 1.2)).mean((2, 3)),
            mean_abs_ratio_change=np.abs(ratio - 1).mean((2, 3)),
            raw_R=r.mean((2, 3)),
            iw_R=(w * r).mean((2, 3)),
            F=ok.mean((2, 3)),
            NC=s[..., 1].mean((2, 3)),
            PDMS=pdms.mean((2, 3)),
            max_R=r.max(-1).mean(-1),
            match90=support.sum(-1).mean(-1),
            feasible_labels=labels.any(-2).sum(-1).mean(-1),
            matched=(s[..., 8] == z).mean((2, 3)),
            constant=same.mean(-1),
            zero=(r.max(-1) == 0).mean(-1),
            sd_R=r.std(-1).mean(-1),
            ESS=(w.sum(-1) ** 2 / (w**2).sum(-1)).mean(-1),
            w_second=(w**2).mean((2, 3)),
            KL_step=(end * np.log(end / start)).sum(-1).mean(-1),
            KL_base=(end * (np.log(end) - b[ix][:, None])).sum(-1).mean(-1),
            grad_norm=norm(d["grad"]),
            cos_other=cosine_cf,
            cos_other_valid=valid_cf,
            cos_prev=cosine_prev,
            cos_prev_valid=valid_prev,
        )
        if last == 25:
            stat["cos_prev_valid"][0] = False
        assert all(v.shape == (25, 4) for v in stat.values())
        chunks.append(stat)
        checks.append(d["check"])
        times.append(d["seconds"])
        sums += int(r.size)
    assert sums == limit * 4 * 16 * 16
    if limit == 1600:
        receipt = load_json(folder / "complete.json")
        assert (
            receipt["step"] == limit
            and receipt["slots"] == sums
            and receipt["seed"] == seed
        )
        assert files == [item["file"] for item in receipt["blocks"]]
    data = {k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    rows = {}
    for low, high in list(zip(CHECKS, CHECKS[1:])) + [(0, limit)]:
        if high > limit:
            continue
        rows[f"{low+1}-{high}"] = {
            a: reduce({k: v[low:high, i] for k, v in data.items()})
            for i, a in enumerate(ARMS)
        }
    c = np.concatenate(checks)
    assert max(max(t[1:]) for t in t_gen) < 0.001
    return dict(
        seed=seed,
        steps=limit,
        slots=sums,
        reads=limit * 16,
        files=files,
        errors=errors,
        check_counts=c[..., :4].sum((0, 1)).astype(int).tolist(),
        scalar_max=float(c[..., 4].max()),
        replay_generation=t_gen,
        wall=sum(seconds),
        seconds=np.concatenate(times).sum(0).tolist(),
        updates=rows,
        clipping=False,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--limit", type=int, default=1600)
    ap.add_argument("--kind", choices=["fixed", "relative"], default="fixed")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        d = read_seed(args.run, seed, args.limit, args.kind)
        write_json(args.out / f"train-{seed}-{args.limit}.json", d)
        print(seed, d["steps"], d["slots"], d["errors"], d["check_counts"], flush=True)
