from select_ic import *
from fit_ic import extract, raw, unit, features
from data19 import logs, bootstrap, ok, ade
from mechanisms import policy_density_ratio


def power(diff, n, delta):
    # pilot distribution of log means. Monte Carlo resample unequal log sizes.
    diff = np.asarray(diff, float)
    sd = diff.std(ddof=1)
    if sd == 0:
        return dict(n=len(diff), sd=sd, needed=None)
    rng = np.random.default_rng(411)

    def sim(k):
        ix = rng.integers(0, len(diff), (4000, k))
        z = diff[ix] - np.average(diff, weights=n) + delta
        w = np.array(n)[ix]
        m = (z * w).sum(1) / w.sum(1)
        se = ((w * (z - m[:, None])) ** 2).sum(1) ** 0.5 / w.sum(1)
        return float((abs(m) > 1.96 * se).mean())

    need = max(2, int(np.ceil((2.8 * sd / delta) ** 2)))
    return dict(
        n=len(diff),
        sd=sd,
        delta=delta,
        needed=need,
        power_current=sim(len(diff)),
        power_estimate=sim(min(need, 500)),
    )


def compare():
    pred = dict(np.load(X / "pred.npz"))
    diag = dict(np.load(X / "diag.npz"))
    cal, dc = extract("cal")
    pilot, dp = extract("pilot")
    c = get(X / "choice.json")
    ref = get(X / "select_reference.json")["best"]
    trial = get(X / "select_cal.json")["best"]
    rr, a, keys, y = load("eval")
    n = len(rr)
    ci = bootstrap(rr)
    groups = logs(rr)[1]
    j = np.ones(n, bool)
    ret = y[..., 0]
    assert y.shape == (512, 4, 407, 7)
    mid = ret.mean(1)
    pts = a["p"].reshape(n, 4, len(keys), 8, 3)
    static = lambda x: np.array([keys.index(x.replace("@", str(i))) for i in range(3)])
    methods = {}
    for name in keys:
        if name.startswith(("cross_0_", "plain_0_")):
            methods[name.replace("_0_", "_@_", 1)] = static(
                name.replace("_0_", "_@_", 1)
            )
    for name in ("action_@", "det_@"):
        methods[name] = static(name)
    codes = lambda m: m.split("_")[0] + "_@_" + "_".join(m.split("_")[1:]) + "_0.05"
    primary = "cross_@_" + c["cross"]["best"] + "_0.05"
    standard = codes(trial)
    best = codes(ref)
    diag_rows = []
    values = {}
    predout = {}
    for method, idx in methods.items():
        pos = method.split("_")[2] if method.count("_") >= 2 else "other"
        base = keys.index("det") if method == "det_@" else 0
        v = mid[:, idx]
        adv = v - mid[:, base, None]
        values[method] = adv
        scores = y[:, :, idx]
        row = dict(
            domain="navsim",
            method=method,
            position=pos,
            n=n,
            groups=len(np.unique(groups)),
            fit_frames=512,
            fit_per_seed=49152,
            repeat=4,
            baseline=mid[:, base].mean(),
            value=v.mean(),
            seed=adv.mean(0),
            delta=ci(adv.mean(1), j),
            fxep=(ok(scores) * scores[..., 3]).mean(),
            F=ok(scores).mean(),
            EP=scores[..., 3].mean(),
            fails=[(scores[..., k] < 0.999999).mean() for k in (1, 2, 4, 5, 6)],
            ADE=ade(pts[:, :, idx], pts[:, :, base : base + 1]).mean(),
        )
        if idx.max() < a["energy"].shape[-1]:
            row.update(
                rms=np.sqrt(a["energy"][:, :, idx].mean() / 24),
                saturation=a["sat"][:, :, idx].mean(),
            )
        if pos.isdigit():
            r = int(pos)
            row.update({k: diag["pdms_" + k][:, r].mean() for k in "TDCB"})
            if method.endswith(("0.01", "0.05", "0.2")):
                m, t = method.split("_")[0], method.split("_")[3]
                rho = float(method.split("_")[-1])
                row["predicted"] = np.mean(
                    [pred[f"{m}_{s}_{pos}_{t}"] for s in range(3)]
                ) * np.sqrt(2 * rho)
        diag_rows.append(row)
    # Held-out finite tilt, common base and paired random draws.
    weights = dict(np.load(X / "weights.npz"))
    for r in range(6):
        pp = []
        for s in range(3):
            x = raw(cal, "plain", 31120 + s)
            phi = features(
                dc["obs"],
                dc["mu"][:, (3 + s) * 96 : (4 + s) * 96, r - 1]
                if r
                else np.zeros_like(x[:, :, 0]),
            )
            wt = weights[f"cross_{s}_{r}_prefix"]
            direction = unit(phi @ wt[1:] + wt[0])
            ratio = policy_density_ratio(x[:, :, r], direction, 0.5)
            z = dc["score"][:, (3 + s) * 96 : (4 + s) * 96, 0]
            pp.append(np.mean((ratio - 1) * (z - 1)))
        predout[r] = [np.mean(pp), values[f"cross_@_{r}_prefix_tilt"].mean()]
    comparisons = {
        "cross": values[primary],
        "short": values[standard],
        "reference": values[best],
        "T": values["cross_@_" + str(c["max_T"]) + "_static_0.05"],
        "reward_variance": values["cross_@_" + str(c["max_variance"]) + "_static_0.05"],
        "max_sd": values["cross_@_0_static_0.05"],
        "uniform": np.mean([values[f"cross_@_{r}_static_0.05"] for r in range(6)], 0),
        "all": values["cross_@_all"],
        "D0": values["det_@"] + mid[:, keys.index("det"), None] - mid[:, 0, None],
        "plain_pred": values["plain_@_" + c["plain"]["best"] + "_0.05"],
        "shuffle": values["cross_@_4_shuffled_0.05"],
        "placebo": values["cross_@_4_placebo_0.05"],
        "static4": values["cross_@_4_static_0.05"],
        "action": values["action_@"],
    }
    result = dict(
        primary=primary,
        trial=standard,
        reference=best,
        base=mid[:, 0].mean(),
        det=mid[:, keys.index("det")].mean(),
        tilt=predout,
        contrasts={},
        by_log=[],
        pilot={},
    )
    for k, x in comparisons.items():
        result["contrasts"][k] = dict(
            adv=ci(x.mean(1), j),
            seed=x.mean(0),
            primary_minus=ci((comparisons["cross"] - x).mean(1), j),
            regret=ci((comparisons["reference"] - x).mean(1), j),
        )
    for g in np.unique(groups):
        result["by_log"].append(
            dict(
                n=int((groups == g).sum()),
                **{k: v[groups == g].sum(0) for k, v in comparisons.items()},
            )
        )
    for k, z in diag.items():
        stat = bootstrap(pilot)
        result["pilot"][k] = [stat(col, np.ones(len(pilot), bool)) for col in z.T]
    # size planning from development calibration, not the final evaluation
    rc, ac, kc, yc = load("cal")
    idx = lambda t: [kc.index(t.replace("@", str(i))) for i in range(3)]
    val = yc[:, :, :, 0]
    eff = (val[:, :, idx(primary)] - val[:, :, idx(standard)]).mean((1, 2))
    g = logs(rc)[1]
    counts = np.bincount(g)
    result["development_power"] = power(np.bincount(g, eff) / counts, counts, 0.01)
    dump(X / "diagnostics.json", diag_rows)
    dump(X / "comparison.json", result)
    print(primary, standard, best)
    for k in ("cross", "short", "shuffle", "reference", "D0"):
        print(k, result["contrasts"][k])


if __name__ == "__main__":
    compare()
