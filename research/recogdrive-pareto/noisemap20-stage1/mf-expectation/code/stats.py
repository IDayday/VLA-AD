"""Average new draws within a request before integrating over the distribution of the single request."""
import argparse
import numpy as np
from pathlib import Path
from panels import paired, read
from held_policy import (
    BASE,
    BANK,
    ARMS,
    SEEDS,
    sha,
    weights,
    get_prob,
    load_json,
    write_json,
)
from repeated import base, latents, KEYS


def checked(root, fold, name="standard", audit=True):
    f = root / name / (fold + ".npz")
    meta = load_json(f.with_suffix(".json"))
    assert meta["file"] == sha(f) and meta["keys"] == list(KEYS)
    if audit:
        audit = load_json(f.with_suffix(".original.json"))
        assert (
            audit["file"] == meta["file"]
            and audit["calls"] == meta["calls"] == meta["frames"] * 256
        )
        assert audit["hashes"]["scenes"] == meta["replay"]["sha"]
        assert (
            max(audit["max_abs"]) < 1.0e-6
            and not any(audit["counts"][1:])
            and not audit["bad"]
        )
        meta["original"] = audit
    bank = read(BANK / (fold + "-137.npz"))
    assert bank["token"].tolist() == (BANK / (fold + ".txt")).read_text().splitlines()
    with np.load(f, allow_pickle=False) as m:
        x, b, h, s = m["x"], m["b"], m["h"], m["score"]
        eta = base(bank["token"])
        np.testing.assert_array_equal(m["eta"], eta)
        np.testing.assert_array_equal(m["z"], np.tile(np.arange(8), len(KEYS))[:, None])
        eps = latents(x, eta, h)
        np.testing.assert_allclose(m["eps"], eps, atol=1e-6, rtol=1e-6)
        if name == "standard":
            assert not h.any() and np.all(m["eps"] == eta[:, :, None])
    with np.load(BASE / "held-fixed" / (fold + ".npz"), allow_pickle=False) as v:
        np.testing.assert_allclose(x, v["x"], atol=3e-6)
        np.testing.assert_allclose(b, v["b"], atol=3e-6)
        x, b = v["x"], v["b"]
    pdms, nc, dac, prog, ttc, comf, direction, g, y = np.moveaxis(s, -1, 0)
    assert np.isfinite(s).all() and s.shape == (len(x), 32, 8, 9)
    assert np.array_equal((s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1), g)
    r = g * pdms
    np.testing.assert_allclose(12 * r, 7 * g + 5 * g * prog, atol=1e-5)
    values = dict(
        R=r,
        F=g,
        PDMS=pdms,
        NC=nc,
        progress=prog,
        FP=g * prog,
        match=g * (y == np.arange(8)),
    )
    return dict(obs=(x, b), meta=meta, logs=bank["log"], values=values, y=y, h=h)


def average(row, logs):
    return np.mean([row[logs == g].mean(0) for g in np.unique(logs)], axis=0)


def deltas(d, logs):
    # [frame, seed, arm, repeat] final minus comparator, same repeat at both ends.
    v = average(d.mean(1), logs)
    assert v.shape == (4, len(KEYS))
    return {
        a: dict(
            values=r.tolist(),
            positive=int((r > 0).sum()),
            first=float(r[:16].mean()),
            second=float(r[16:].mean()),
            mean=float(r.mean()),
            sd=float(r.std(ddof=1)),
        )
        for a, r in zip(ARMS, v)
    }


def distributions(root, fold, d):
    p = get_prob(weights(root), *d["obs"])
    with np.load(BASE / ("held-" + root.name) / (fold + ".npz")) as arr:
        np.testing.assert_allclose(p, arr["prob"], rtol=3e-6, atol=3e-8)
    return p


def reduce(d, p, top):
    policy = np.eye(8)[p.argmax(-1)] if top else p
    values = {
        k: np.einsum("nstaz,nz->nsta", policy, v.mean(1))
        for k, v in d["values"].items()
    }
    values["TV"] = abs(p - p[:, :, 0:1]).sum(-1) / 2
    if top:
        z = p.argmax(-1)
        values["switch"] = z != z[:, :, 0:1]
        # Compare actual tracked labels after an intervention under identical noise.
        y = d["y"]
        views = np.arange(len(z))[:, None, None, None]
        equal = (y[:, :, None, :] == y[:, :, :, None]).mean(1)
        values["different_execution"] = 1 - equal[views, z, z[:, :, 0:1]]
        assert np.all(values["different_execution"] <= values["switch"])
    keyed = np.einsum(
        "nsaz,nkz->nsak", policy[:, :, -1] - policy[:, :, 0], d["values"]["R"]
    )
    np.testing.assert_allclose(
        keyed.mean(-1), values["R"][:, :, -1] - values["R"][:, :, 0], atol=1e-10
    )
    return values, keyed


def dump(dst, label, logs, data, keys):
    result = paired(data, logs)
    result["end_difference_by_key"] = deltas(keys, logs)
    for a in ARMS:
        v = result["arms"][a]["last_minus_initial"]["R"]["mean"]
        assert abs(v - result["end_difference_by_key"][a]["mean"]) < 1e-12
    print(
        label,
        [
            (
                a,
                *[
                    round(r["last_minus_initial"]["R"][k] * 100, 4)
                    for k in ["mean", "low", "high"]
                ],
            )
            for a, r in result["arms"].items()
        ],
        flush=True,
    )
    write_json(dst / (label + ".json"), result)


def main(root, dest, full, preview):
    dest.mkdir(exist_ok=True, parents=True)
    for f in ["cal", "eval"]:
        d = checked(root, f, audit=not preview)
        write_json(dest / (f + "-source.json"), d["meta"])
        for which in ["top1", "soft"]:
            a, k = reduce(d, distributions(BASE / "fixed", f, d), which == "top1")
            dump(dest, f + "-fixed-" + which, d["logs"], a, k)
            if full:
                b, l = reduce(
                    d, distributions(BASE / "relative", f, d), which == "top1"
                )
                dump(dest, f + "-relative-" + which, d["logs"], b, l)
                diff = {q: b[q].astype(float) - a[q].astype(float) for q in a}
                dump(dest, f + "-contrast-" + which, d["logs"], diff, l - k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--preview", action="store_true")
    main(**vars(parser.parse_args()))
