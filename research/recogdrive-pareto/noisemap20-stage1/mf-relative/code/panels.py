"""Uncertainty with paired source logs and training replicates. Never resample individual proposals."""
import argparse
from pathlib import Path
import numpy as np
from held_policy import (
    BASE,
    BANK,
    SEEDS,
    ARMS,
    CHECKS,
    KEYS,
    weights,
    get_prob,
    actions,
    sha,
    write_json,
    load_json,
    split_check,
)
from p2_schedule import read

REPS = 10000
DF = np.diff(np.asarray(CHECKS, dtype=float))
AUC = (np.r_[0.0, DF] + np.r_[DF, 0.0]) / (2 * CHECKS[-1])


def collapse(d, names):
    return {k: float(x) for k, x in zip(names, d)}


def bootstrap(nlog, nseeds, B=REPS):
    rng = np.random.default_rng(802050)

    def counts(n):
        ix = rng.integers(n, size=(B, n))
        v = np.zeros((B, n))
        np.add.at(v, (np.arange(B)[:, None], ix), 1.0 / n)
        return v

    g = counts(nlog)
    seed = counts(nseeds)
    return (g[:, :, None] * seed[:, None, :]).reshape(B, nlog * nseeds)


def paired(x, logs, reps=REPS):
    # x: mapping to [frame, seed, step, arm]. One fixed set of indices for all metrics.
    names = list(x)
    data = np.stack(list(x.values()), axis=-1).astype(float)
    assert data.shape == (len(logs), len(SEEDS), len(CHECKS), len(ARMS), len(names))
    assert (
        np.isfinite(data).all()
        and max(abs(AUC.sum() - 1), abs(AUC @ CHECKS - 800)) < 1e-9
    )
    unique = np.unique(logs)
    v = np.stack([data[logs == j].mean(0) for j in unique])
    per_seed = v.mean(0)
    frame = data.mean((0, 1))
    mean = per_seed.mean(0)
    weights_ = bootstrap(len(unique), len(SEEDS), reps)
    draws = (weights_ @ v.reshape(weights_.shape[1], -1)).reshape(reps, *mean.shape)

    def output(a):
        # Labels in the enclosing object give the common ordering.
        return {name: a[..., j].tolist() for j, name in enumerate(names)}

    def quantify(y, b):
        lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
        return {
            name: dict(mean=float(pt), low=float(l), high=float(h))
            for name, pt, l, h in zip(names, y, lo, hi)
        }

    auc = np.einsum("t,tak->ak", AUC, mean)
    auc_draw = np.einsum("t,btak->bak", AUC, draws)
    auc_seed = np.einsum("t,stak->sak", AUC, per_seed)
    auc_frame = np.einsum("t,tak->ak", AUC, frame)
    out = {}
    for j, name in enumerate(ARMS):
        col = dict(
            log_equal=output(mean[:, j]),
            frame_equal=output(frame[:, j]),
            per_seed={
                str(seed): output(per_seed[i, :, j]) for i, seed in enumerate(SEEDS)
            },
            auc_seeds=output(auc_seed[:, j]),
            auc_frame=output(auc_frame[j]),
        )
        for label, y, b, ref, base in [
            ("last", mean[-1, j], draws[:, -1, j], mean[-1, 0], draws[:, -1, 0]),
            ("area", auc[j], auc_draw[:, j], auc[0], auc_draw[:, 0]),
        ]:
            col[label] = quantify(y, b)
            col[label + "_minus_initial"] = quantify(y - mean[0, j], b - draws[:, 0, j])
            col[label + "_minus_iid"] = quantify(y - ref, b - base)
        out[name] = col
    return dict(
        frames=len(logs),
        logs=len(unique),
        steps=CHECKS,
        seeds=SEEDS,
        bootstrap=reps,
        arms=out,
    )


def outcomes(scores, z, p):
    assert scores.shape == (*z.shape, 9)
    pdms, nc, dac, progress, ttc, comfort, direction, f, y = np.moveaxis(scores, -1, 0)
    np.testing.assert_array_equal(f, (scores[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    np.testing.assert_allclose(
        pdms, nc * dac * (5 * progress + 5 * ttc + 2 * comfort) / 12, atol=1.0e-6
    )
    r = f * pdms
    return dict(
        R=r,
        PDMS=pdms,
        F=f,
        NC=nc,
        progress=progress,
        match_F=(z == y) * f,
        match90=(r >= 0.9) & (z == y),
        switch=z != z[:, :, 0:1],
        kl=(p * np.log(p / p[:, :, 0:1])).sum(-1),
    )


def conditional(bank, p, top):
    k = p.argmax(-1)
    values = dict(
        R=bank["F"] * bank["PDMS"], PDMS=bank["PDMS"], F=bank["F"], NC=bank["NC"]
    )

    def reduce(v):
        a = v.mean(-1)
        if top:
            return a[np.arange(len(k))[:, None, None, None], k]
        return np.einsum("nstak,nk->nsta", p, a)

    return {m: reduce(v) for m, v in values.items()}


def changes(metric, z):
    # Diagnostic frame counts for each seed, not the bootstrap unit.
    end = metric[:, :, -1]
    out = {}
    for i, arm in enumerate(ARMS):
        out[arm] = {}
        for j, seed in enumerate(SEEDS):
            values = {}
            for tag, v in [("initial", metric[:, j, 0, i]), ("iid", end[:, j, 0])]:
                d = end[:, j, i] - v
                baseline = z[:, j, 0, i] if tag == "initial" else z[:, j, -1, 0]
                same = z[:, j, -1, i] == baseline
                assert np.max(np.abs(d[same]), initial=0.0) <= 1.0e-5
                values[tag] = dict(
                    switched=int((~same).sum()),
                    better=int((d > 1.0e-6).sum()),
                    worse=int((d < -1.0e-6).sum()),
                    tie=int((np.abs(d) <= 1.0e-6).sum()),
                    winner_gt02=int((d > 0.02).sum()),
                    loss_gt02=int((d < -0.02).sum()),
                )
            out[arm][str(seed)] = values
    return out


def fold_results(run, held, fold, dest):
    file = held / (fold + ".npz")
    meta = load_json(file.with_suffix(".json"))
    assert meta["file"] == sha(file) and meta["keys"] == list(KEYS)
    with np.load(file, allow_pickle=False) as r:
        d = {k: r[k] for k in r.files}
    bank = read(BANK / (fold + "-137.npz"))
    assert bank["source"] == "ManeuverFlow" and bank["seed"] == 137
    assert bank["token"].tolist() == (BANK / (fold + ".txt")).read_text().splitlines()
    logs = bank["log"]
    np.testing.assert_array_equal(weights(run), d["w"])
    p = get_prob(d["w"], d["x"], d["b"])
    np.testing.assert_allclose(d["prob"], p, atol=1.0e-14)
    z, u, eps = actions(bank["token"], p)
    np.testing.assert_array_equal(z, d["z"])
    np.testing.assert_array_equal(u, d["u"])
    np.testing.assert_array_equal(eps, d["eps"])
    assert meta["single_calls"] == len(z) * 144 and meta["frames"] == len(logs)
    for i, which in enumerate(["top1", "soft"]):
        x = outcomes(d["score"][..., i, :], z[..., i], p)
        for k, v in x.items():
            np.testing.assert_allclose(
                v[:, :, 0],
                np.broadcast_to(v[:, 0:1, 0, 0:1], v[:, :, 0].shape),
                atol=1.0e-5,
            )
        result = paired(x, logs)
        result["changes"] = changes(x["R"], z[..., i])
        write_json(dest / f"{fold}-{which}.json", result)
        aux = paired(conditional(bank, p, i == 0), logs)
        write_json(dest / f"{fold}-bank-{which}.json", aux)
        print(
            fold,
            which,
            "end vs initial",
            [
                (arm, round(result["arms"][arm]["last_minus_initial"]["R"]["mean"], 6))
                for arm in ARMS
            ],
            flush=True,
        )
    return meta


def test():
    # A small synthetic case with unequal log sizes and non-identical seeds.
    n = 19
    logs = np.array([3] * 11 + [4] * 7 + [5])
    raw = np.random.default_rng(93).uniform(size=(n, 3, 6, 4))
    raw[:, 1] = 0.0
    raw[:, 2] = 1.0
    raw[..., 1] = raw[..., 0] + 0.125
    out = paired({"u": raw}, logs, reps=1000)
    x = out["arms"]["stratified"]
    for k in ["last_minus_iid", "area_minus_iid"]:
        np.testing.assert_allclose(list(x[k]["u"].values()), 0.125)
    a = np.stack([raw[logs == g].mean(0) for g in np.unique(logs)]).mean((0, 1))
    np.testing.assert_allclose(x["log_equal"]["u"], a[:, 1])
    np.testing.assert_allclose(
        x["area"]["u"]["mean"], np.trapz(a[:, 1], x=CHECKS) / 1600
    )
    assert np.max(abs(a[:, 1] - np.mean(raw, axis=(0, 1))[:, 1])) > 0.01
    # Compare vectorized class integration to a literal evaluation.
    r = np.random.default_rng(527)
    bank = {m: r.random((n, 8, 16)) for m in ["F", "PDMS", "NC"]}
    p = r.dirichlet(np.ones(8), size=(n, 3, 6, 4))
    for top in (False, True):
        y = conditional(bank, p, top)
        a = (bank["F"] * bank["PDMS"]).mean(-1)
        for b in np.ndindex(y["R"].shape):
            v = a[b[0]]
            ref = v[p[b].argmax()] if top else p[b] @ v
            np.testing.assert_allclose(y["R"][b], ref)
    print("OK: paired logging, resampled seed and log indices, area, held integration")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--held", type=Path)
    ap.add_argument("--out", type=Path)
    opt = ap.parse_args()
    test()
    if opt.run:
        opt.out.mkdir(exist_ok=True, parents=True)
        meta = {"folds": split_check()}
        for f in ["cal", "eval"]:
            meta[f] = fold_results(opt.run, opt.held, f, opt.out)
        write_json(opt.out / "heldout.json", meta)
