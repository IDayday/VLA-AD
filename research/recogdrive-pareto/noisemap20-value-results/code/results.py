"""Deployment comparisons. First average keys, then rows within each log."""
from stats20 import *
from export_bridge import cohort
import sys

ids = cohort()[128:]
logs = GROUP[ids]


def weight(g):
    _, k, c = np.unique(g, return_inverse=True, return_counts=True)
    return 1 / len(c) / c[k]


def pairs(a, b, sw):
    d = change(a, b)
    lost = (b["F"] > 0) & (a["F"] == 0)
    gain = (a["F"] > 0) & (b["F"] == 0)
    r = ci(d, logs)
    w = weight(logs)
    n = (sw * w).sum()
    y = d["S"]
    aug = dict(
        lose_F=lost,
        get_F=gain,
        lose_DAC=(b["DAC"] == 1) & (a["DAC"] < 1),
        loss_cost=lost * np.maximum(-y, 0),
        switch=sw,
        retained_joint=(a["W90"] * b["W90"]),
        prior_high=b["W90"],
    )
    for k, mask in dict(
        kept=(a["F"] * b["F"]) > 0,
        failed=(a["F"] + b["F"]) == 0,
        lost=lost,
        gained=gain,
    ).items():
        aug["mass_" + k] = mask
        aug["deltaS_" + k] = y * mask
    aux = ci(aug, logs)
    assert (
        abs(
            sum(aux["deltaS_" + k][0] for k in ["kept", "failed", "lost", "gained"])
            - r["S"][0]
        )
        < 1e-7
    )
    ix = np.argsort(y.ravel())
    p = (np.broadcast_to(w[:, None] / y.shape[1], y.shape)).ravel()[ix]
    tail = (
        -(np.diff(np.minimum(0.05, np.r_[0, np.cumsum(p)])) * y.ravel()[ix]).sum()
        / 0.05
    )
    return dict(
        delta=r,
        protection=ok(r),
        events=aux,
        tail5_loss=tail * 100,
        old_high_retained=aux["retained_joint"][0] / aux["prior_high"][0],
        score_per_switch=r["S"][0] / n if n else None,
        lost_pass_per_100_switches=aux["lose_F"][0] / n if n else None,
    )


def evaluate(names):
    outcomes = {}
    options = {}
    out = dict(levels={}, comparisons={}, inference={}, key_delta={}, coverage={})
    for name in names:
        f = np.load(ROOT / "direct" / name / "scores.npz")
        np.testing.assert_array_equal(ids, f["row"])
        y = f["y"]
        z = f["z"]
        assert np.isfinite(y).all() and y.shape == (256, len(f["names"]), 2, 9)
        np.testing.assert_array_equal(
            y[..., 7], (y[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
        )
        known = name not in ("A", "B", "IL")
        out["inference"][name] = dict(
            weights=str(f["sha"]),
            calls=len(f["elapsed"]),
            seconds_p50_p95=np.quantile(f["elapsed"], [0.5, 0.95]),
        )
        for j, k in enumerate(f["names"]):
            a = y[:, j]
            s, n, d, p, t, c, h, ff, b = np.moveaxis(a, -1, 0)
            opt = z[:, j]
            v = dict(
                S=s, NC=n, DAC=d, P=p, TTC=t, comfort=c, direction=h, F=ff, R=ff * s
            )
            if known:
                w = ff * (b == opt[:, None])
                v.update(
                    W=w, WS=w * s, WP=w * p, W80=w * (s >= 0.8), W90=w * (s >= 0.9)
                )
                out["coverage"][k] = dict(
                    chosen=groups(
                        dict(enumerate((opt[:, None] == np.arange(8)).T)), logs
                    ).mean(0)
                )
            outcomes[k] = v
            options[k] = opt
            out["levels"][k] = ci(v, logs)
    for k in options:
        if k in ("D0", "neg", "High", "A", "B", "IL"):
            continue
        ref = "High" if k == "HighR" else "neg" if k == "negR" else "D0"
        for b in (
            [ref, "FullFP", "H2", "V1_matched", "V2_matched", "FullFP_matched"]
            if k == "V3"
            else [ref]
        ):
            key = k + "-" + b
            out["comparisons"][key] = pairs(
                outcomes[k], outcomes[b], options[k] != options[b]
            )
            out["key_delta"][key] = [
                ci(
                    {
                        name: val[:, i]
                        for name, val in change(outcomes[k], outcomes[b]).items()
                    },
                    logs,
                )
                for i in range(2)
            ]
        if ref == "D0":
            print(
                k, *(round(i, 2) for i in out["comparisons"][k + "-D0"]["delta"]["S"])
            )
    for k in ["D0", "neg", "High", "A", "B", "IL"]:
        if k in outcomes:
            print(k, round(out["levels"][k]["S"][0], 2))
    if "D0" in outcomes:
        for b in ("A", "B", "IL", "negR", "HighR"):
            if b in outcomes:
                out["comparisons"]["V3-" + b] = dict(
                    delta=ci(change(outcomes["V3"], outcomes[b]), logs)
                )
        assert (
            np.array_equal(options["V3"], options["ungated"])
            if json.loads((ROOT / "lock.json").read_text())["grid"]["V3"]["chosen"][
                "config"
            ][1:]
            == [0, 1.0, 1.0, 1.0]
            else True
        )
        out["switch_agreement"] = ci(
            dict(
                shift=options["V3"] == options["shift_same"],
                ungated=options["V3"] == options["ungated"],
            ),
            logs,
        )
    dump(ROOT / "single.json", out)


if __name__ == "__main__":
    evaluate(sys.argv[1:])
