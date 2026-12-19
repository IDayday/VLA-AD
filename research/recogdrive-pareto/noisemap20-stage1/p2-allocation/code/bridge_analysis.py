"""Matched allocation effects for frozen checkpoints, with and without a shared router."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import p2_schedule as ps
from diagnose import diagnose

KEYS = [239, 91, 137]
BOOT = 4000
NAMES = ("D0", "neg", "High")


def read(path):
    header = json.loads((path / "scored.json").read_text())
    src = path / "scored.npz"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == header["file"]
    assert header["keys"] == KEYS and header["checks"]["calls"] == 147456
    with np.load(src, allow_pickle=False) as f:
        a = dict(f)
    assert len(np.unique(a["idx"])) == len(np.unique(a["token"])) == 384
    assert np.array_equal(a["keys"], KEYS)
    assert np.isfinite(a["score"]).all()
    assert a["score"].shape == (384, 3, 8, 16, 7)
    assert np.isin(a["y"], np.arange(8)).all()
    np.testing.assert_array_equal(
        a["F"], (a["score"][..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
    )
    assert a["pi"].shape == (384, 8)
    np.testing.assert_allclose(a["pi"].sum(axis=1), 1, atol=1e-6)
    return header, a


def banks(d, pi, mask, name):
    return [
        dict(
            source="ReCogDrive/" + name,
            seed=k,
            token=d["token"][mask],
            log=d["log"][mask],
            pi=pi[mask].astype(float),
            F=d["F"][mask, j],
            label=d["y"][mask, j],
            PDMS=d["score"][mask, j, ..., 0],
            NC=d["score"][mask, j, ..., 1],
        )
        for j, k in enumerate(KEYS)
    ]


def effects(data, g):
    a, b, c = data
    pi = a["pi"]
    ref = ps.rollout(a, "uniform", pi)
    base = ps.per_class(ref, ref["F"])
    stats = {}
    for arm in ("uniform", "top1", "top3", "feedback"):
        cols = []
        for bank in (b, c):
            pool = ps.rollout(bank, arm, pi)
            r = pool["F"] * pool["PDMS"]
            y, _ = ps.measure(base, pool)
            y["R"] = r.mean(axis=1)
            assert np.array_equal(y["feasible_best_zero_empty"], r.max(1))
            y["single_R"] = r[:, 0]
            y["single_F"] = pool["F"][:, 0]
            y["single_PDMS"] = pool["PDMS"][:, 0]
            y["single_NC"] = pool["NC"][:, 0]
            y["full_best"] = (bank["F"] * bank["PDMS"]).max((1, 2))
            assert (y["full_best"] >= r.max(1)).all()
            cols.append(y)
        stats[arm] = {
            k: ps.by_log(np.mean([u[k] for u in cols], axis=0), g) for k in cols[0]
        }
    return stats


def common_risk(lhs, rhs, g, weights):
    def gather(bank, req, j):
        row = np.arange(len(req))
        f, score, lab, nc = [bank[k][row, req, j] for k in ("F", "PDMS", "label", "NC")]
        z = req if f.ndim == 1 else req[:, None]
        return dict(
            hit=f & (score >= 0.90 - ps.TOL) & (lab == z), F=f, NC=nc, R=f * score
        )

    pi = lhs[0]["pi"]
    np.testing.assert_array_equal(pi, rhs[0]["pi"])
    best, second = np.argsort(-pi, axis=1, kind="stable")[:, :2].T
    rows = {}
    for n in [1, 2, 4, 8]:
        pairs = []
        for i in (1, 2):
            banks = (lhs[i], rhs[i])
            prior = [gather(x, best, slice(0, n)) for x in banks]
            failed = [~p["hit"].any(axis=1) for p in prior]
            same = failed[0] & failed[1]
            row = dict(risk=same)
            for j, x in enumerate(banks):
                before = prior[j]["R"].max(axis=1)
                for tag, req, t in (("switch", second, 0), ("retry", best, n)):
                    d = gather(x, req, t)
                    d["delta_best"] = np.maximum(0, d["R"] - before)
                    d["improve_02"] = d["R"] >= np.maximum(0.9, before + 0.02) - ps.TOL
                    for k, v in d.items():
                        row[f"{j}/{tag}/{k}"] = same * v
            pairs.append(row)
        means = {k: ps.by_log(np.mean([u[k] for u in pairs], 0), g) for k in pairs[0]}
        mass = means["risk"]
        good = weights @ mass > 0
        num_logs = int((mass > 0).sum())
        summary = dict(
            risk_by_key=[int(p["risk"].sum()) for p in pairs],
            logs=num_logs,
            paired_mass=float(mass.mean()),
            valid_resamples=int(good.sum()),
        )

        def ci(v):
            val = (weights[good] @ v) / (weights[good] @ mass)
            return dict(
                mean=float(v.sum() / mass.sum()),
                ci95=np.quantile(val, [0.025, 0.975]).tolist()
                if num_logs >= 2
                else None,
            )

        if num_logs:
            for k in ("hit", "F", "NC", "R", "delta_best", "improve_02"):
                vals = {}
                contrast = []
                for j, t in enumerate(("first", "second")):
                    a, b = [means[f"{j}/{tag}/{k}"] for tag in ("retry", "switch")]
                    contrast.append(b - a)
                    vals[t] = dict(retry=ci(a), switch=ci(b), change=ci(b - a))
                vals["interaction"] = ci(contrast[0] - contrast[1])
                summary[k] = vals
        rows[str(n)] = summary
    return rows


def diff(a, b):
    assert set(a) == set(b)
    return {k: v - b[k] for k, v in a.items()}


def fold_report(models, fold):
    main = models["D0"]
    mask = main["fold"] == fold
    keys, g = np.unique(main["log"][mask], return_inverse=True)
    g = g.ravel()
    l = len(keys)
    assert (int(mask.sum()), l) == [(128, 12), (256, 13)][fold - 1]
    w = np.random.default_rng(191982).multinomial(l, np.full(l, 1 / l), BOOT) / l
    reports, cached, estimates = {}, {}, {}
    for name, d in models.items():
        for router in ["D0"] if name == "D0" else ["D0", name]:
            tag = name + "-" + router
            a = banks(d, models[router]["pi"], mask, name)
            report = ps.analyze(*a, bootstrap=BOOT)
            # Same estimator as the MF finite-pool control. Keep only the
            # additional 128-draw diagnostics and cross-check the 16-slot levels.
            audit = diagnose(a)
            for arm, row in audit["arms"].items():
                assert (
                    row["counts"]["strict_repeat"]
                    == report["arms"][arm]["frame_counts"]["repeat_strict_any"]
                )
                for metric, point in row["values"].items():
                    target = (
                        "repeat_strict_any" if metric == "strict_repeat" else metric
                    )
                    np.testing.assert_allclose(
                        point["mean"],
                        report["arms"][arm]["log_equal"][target]["mean"],
                        atol=1e-9,
                    )
            report["upper"] = {
                k: v for k, v in audit.items() if k not in ("arms", "versus_top1")
            }
            e = effects(a, g)
            for arm, v in e.items():
                for k, m in v.items():
                    val = report["arms"][arm]["log_equal"].get(k)
                    if val is not None:
                        np.testing.assert_allclose(m.mean(), val["mean"], atol=1e-9)
            report["levels"] = {arm: ps.intervals(v, w) for arm, v in e.items()}
            change = diff(e["uniform"], e["top1"])
            report["uniform_minus_top1"] = ps.intervals(change, w)
            cached[tag] = a
            estimates[tag] = e
            reports[tag] = report
    paired = {}
    for x, y in [("D0", "neg"), ("High", "D0"), ("High", "neg")]:
        if x not in models or y not in models:
            continue
        key1, key2 = x + "-D0", y + "-D0"
        u, v = estimates[key1], estimates[key2]
        by_arm = {k: diff(u[k], v[k]) for k in u}
        paired[x + "-" + y] = dict(
            by_arm={k: ps.intervals(vals, w) for k, vals in by_arm.items()},
            interaction=ps.intervals(diff(by_arm["uniform"], by_arm["top1"]), w),
            common=common_risk(cached[key1], cached[key2], g, w),
        )
    return reports, paired


def main(folder, dest, quick):
    names = NAMES[:2] if quick else NAMES
    models, meta = {}, {}
    for n in names:
        meta[n], data = read(folder / n)
        assert meta[n]["name"] == n
        if n != "D0":
            for k in ("fold", "idx", "token", "log", "eps", "keys"):
                np.testing.assert_array_equal(models["D0"][k], data[k])
            assert meta[n]["epoch"] == meta["D0"]["epoch"]
        models[n] = data
    dest.mkdir(exist_ok=True, parents=True)

    def save(name, out):
        (dest / (name + ".json")).write_text(
            json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
        )

    save("checks", meta)
    for j, fold in enumerate(["cal", "eval"], 1):
        details, pairs = fold_report(models, j)
        for k, v in details.items():
            save(fold + "-" + k, v)
        save(fold + "-pairs", pairs)
        row = pairs["D0-neg"]["interaction"]
        for k in [
            "executed_classes",
            "attained_classes",
            "matched_classes",
            "feasible_best_zero_empty",
            "F",
            "NC",
        ]:
            print(fold, k, *(round(v, 5) for v in [row[k]["mean"], *row[k]["ci95"]]))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("folder", type=Path)
    arg.add_argument("dest", type=Path)
    arg.add_argument("--quick", action="store_true")
    main(**vars(arg.parse_args()))
