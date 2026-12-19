"""Evaluate paired interventions on the same latent draws and fixed checkpoint grid."""
import argparse
import numpy as np
from pathlib import Path
from held_policy import (
    BASE,
    BANK,
    SEEDS,
    ARMS,
    CHECKS,
    actions,
    get_prob,
    split_check,
    weights,
    write_json,
)
from conditional import noise, tensors
from panels import paired, outcomes, read
from compare_live import fetch
from compile_run import summary


def delta(x, y):
    return {k: x[k].astype(float) - y[k].astype(float) for k in x}


def compute(run, live, reset, fixed, dest):
    meta = {"folds": split_check()}
    identity = {"folds": meta["folds"]}
    W = weights(run)
    H = tensors(run)
    for fold in ["cal", "eval"]:
        meta[fold], real = fetch(live, fold)
        identity[fold], ctrl = fetch(reset, fold)
        ref, prev = fetch(fixed, fold)
        bank = read(BANK / (fold + "-137.npz"))
        assert (
            bank["token"].tolist() == (BANK / (fold + ".txt")).read_text().splitlines()
        )
        for k in ["x", "b", "z", "u", "eps", "w", "h", "prob"]:
            np.testing.assert_array_equal(ctrl[k], real[k])
        for k in ["u", "eps"]:
            np.testing.assert_array_equal(ctrl[k], prev[k])
        np.testing.assert_array_equal(W, real["w"])
        np.testing.assert_array_equal(H, real["h"])
        np.testing.assert_allclose(
            get_prob(W, real["x"], real["b"]), real["prob"], rtol=1e-12
        )
        z, u, e = actions(bank["token"], real["prob"])
        np.testing.assert_array_equal(real["z"], z)
        np.testing.assert_array_equal(real["eps"], e)
        np.testing.assert_array_equal(real["u"], u)
        computed = noise(real["x"], H, z, e)
        np.testing.assert_allclose(computed, real["latent"], atol=1e-6, rtol=1e-6)
        assert (ctrl["latent"] == e[:, None, None, None]).all()
        for k in ["plan", "score"]:
            for d in [ctrl, prev]:
                np.testing.assert_allclose(
                    real[k][:, :, 0], d[k][:, :, 0], atol=1e-5, rtol=1e-6
                )
        for i, name in enumerate(["top1", "soft"]):
            learned, normal, initial = [
                outcomes(d["score"][..., i, :], d["z"][..., i], d["prob"])
                for d in [real, ctrl, prev]
            ]
            for d, m in zip((real, ctrl, prev), (learned, normal, initial)):
                m["FP"] = m["F"] * m["progress"]
                np.testing.assert_allclose(
                    12 * m["R"], 7 * m["F"] + 5 * m["FP"], atol=1e-5
                )
            for method, t in [
                ("joint", learned),
                ("reset", normal),
                ("noise", delta(learned, normal)),
                ("route", delta(normal, initial)),
                ("total", delta(learned, initial)),
            ]:
                v = paired(t, bank["log"])
                v["held_checksums"] = [
                    j["file"] for j in [meta[fold], identity[fold], ref]
                ]
                write_json(dest / f"{fold}-{name}-{method}.json", v)
                if fold == "eval":
                    print(
                        fold,
                        name,
                        method,
                        [
                            [
                                round(q["last"]["R"][k] * 100, 4)
                                for k in ["mean", "low", "high"]
                            ]
                            for q in v["arms"].values()
                        ],
                        flush=True,
                    )
    write_json(dest / "heldout.json", meta)
    write_json(dest / "reset.json", identity)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for p in ["run", "live", "reset", "fixed", "dest", "audit"]:
        a.add_argument(p, type=Path)
    v = vars(a.parse_args())
    dest = v["dest"]
    dest.mkdir(exist_ok=True, parents=True)
    train = summary(v["run"], v.pop("audit"))
    write_json(dest / "training.json", train)
    compute(**v)
