"""Post-hoc headroom diagnostic. Uses only the previously frozen NAVSIM-V1 pools."""
from pathlib import Path
import json, os, sys
import numpy as np
from p2_schedule import (
    read,
    validate,
    rollout,
    measure,
    per_class,
    TOL,
    ARMS,
    intervals,
    by_log,
)


def diagnose(banks):
    a, b, c = banks
    validate(banks)
    assert [v["seed"] for v in banks] == [239, 91, 137]
    p = b["pi"]
    ref = rollout(a, "uniform", p)
    base = per_class(ref, ref["F"])
    prev = base.max(-1)
    known = base >= 0.0
    valid = prev >= 0
    room = valid & (prev <= 0.98 + TOL)
    n = len(p)
    i = np.arange(n)
    initial = p.argmax(1)
    stats = {}
    for arm in ARMS:
        draws = [measure(base, rollout(x, arm, p)) for x in (b, c)]
        f, g = draws
        joint = (f[1]["strict"] & g[1]["strict"]).any(1)
        q = {
            k: (f[0][k].astype(float) + g[0][k]) * 0.5
            for k in [
                "F",
                "NC",
                "executed_classes",
                "matched_classes",
                "feasible_best_zero_empty",
                "new_gain",
                "within_gain",
            ]
        }
        q["strict_repeat"] = joint
        count = {
            k: [int(y[0][k].sum()) for y in draws]
            for k in ["strict_02", "new_class", "within_02", "rescue"]
        }
        count["strict_repeat"] = int(joint.sum())
        stats[arm] = (q, count, joint)
    best = []
    cross = []
    rewards = []
    for d in b, c:
        flat = {key: d[key].reshape(n, -1) for key in ["label", "PDMS", "F"]}
        best.append(per_class(flat, flat["F"]))
        rewards.append((d["PDMS"] * d["F"]).mean(-1))
    strict = [
        (~known) & valid[:, None] & (y >= np.maximum(0.9, prev + 0.02)[:, None] - TOL)
        for y in best
    ]
    improve = [known & (y >= np.maximum(0.9, prev + 0.02)[:, None] - TOL) for y in best]
    upper = (strict[0] & strict[1]).any(1)
    same = (improve[0] & improve[1]).any(1)
    rescue = (~valid) & (best[0] >= 0).any(1) & (best[1] >= 0).any(1)
    for k in range(2):
        chosen = rewards[1 - k].argmax(1)
        r = rewards[k]
        baseline = r[i, initial]
        v = r[i, chosen]
        fold = (b, c)[k]
        F = fold["F"].mean(-1)
        nc = fold["NC"].mean(-1)
        f0, f1 = F[i, initial], F[i, chosen]
        n0, n1 = nc[i, initial], nc[i, chosen]
        diff_ok = f1 - f0
        diff_short = (f1 - v) - (f0 - baseline)
        np.testing.assert_allclose(diff_ok - diff_short, v - baseline, atol=1.0e-12)
        cross.append(
            dict(
                top1_F=f0,
                other_F=f1,
                delta_F=diff_ok,
                delta_F_shortfall=diff_short,
                top1_NC=n0,
                other_NC=n1,
                delta_NC=n1 - n0,
                top1=baseline,
                other_key=v,
                delta=v - baseline,
                switched=chosen != initial,
                improved=v > baseline + 0.02 + TOL,
                declined=v < baseline - 0.02 - TOL,
                self_selected=r.max(1),
                soft=(p * r).sum(1),
            )
        )
    mean = {k: (s.astype(float) + cross[1][k]) * 0.5 for k, s in cross[0].items()}
    logs, x = np.unique(a["log"], return_inverse=True)
    x = x.ravel()
    weights = np.random.default_rng(802051).multinomial(
        len(logs), np.full(len(logs), 1.0 / len(logs)), 10000
    ) / len(logs)

    def ci(metrics):
        return intervals({k: by_log(v, x) for k, v in metrics.items()}, weights)

    out = {}
    for arm, (v, num, overlap) in stats.items():
        assert not np.any(overlap & ~upper)
        out[arm] = dict(counts=num, values=ci(v))
    diffs = {
        name: ci(
            {
                k: x - stats["top1"][0][k]
                for k, x in stats[name][0].items()
                if k != "strict_repeat"
            }
        )
        for name in ARMS
        if name != "top1"
    }
    full = dict(known_improvement=same, strict_upper=upper, rescue=rescue)
    return dict(
        frames=n,
        logs=len(logs),
        empty=int((~valid).sum()),
        room=int(room.sum()),
        saturated=int((valid & ~room).sum()),
        full_pool_counts={k: int(v.sum()) for k, v in full.items()},
        full_pool_rates=ci(full),
        strict_each_key=[int(v.any(-1).sum()) for v in strict],
        chosen_by_other_key=ci(mean),
        arms=out,
        versus_top1=diffs,
    )


def cut(bank, mask):
    return {
        k: v[mask] if isinstance(v, np.ndarray) and v.ndim else v
        for k, v in bank.items()
    }


def main():
    root = Path(os.environ["BANK"])
    train = read(root / "train-91.npz")
    conf = train["pi"].max(-1)
    t = float(np.quantile(conf, 0.25, method="linear"))
    stats = dict(
        training=len(conf),
        rule="max(pi) <= quantile(train, .25)",
        threshold=t,
        count=int((conf <= t).sum()),
    )
    seen = set(train["log"])
    for f in ("cal", "eval"):
        banks = [read(root / f"{f}-{k}.npz") for k in (239, 91, 137)]
        assert not set(banks[0]["log"]) & seen
        seen.update(banks[0]["log"])
        mask = banks[1]["pi"].max(1) <= t
        assert mask.any() and not mask.all()
        stats[f] = dict(
            natural=diagnose(banks),
            lower=diagnose([cut(b, mask) for b in banks]),
            rest=diagnose([cut(b, ~mask) for b in banks]),
        )
        original = json.loads(
            (
                Path(os.environ["P"]) / f"noisemap19-mf-results/{f}-search.json"
            ).read_text()
        )
        for arm in ARMS:
            actual = stats[f]["natural"]["arms"][arm]
            target = original["arms"][arm]
            for key, v in actual["counts"].items():
                assert (
                    v
                    == target["frame_counts"][
                        "repeat_strict_any" if key == "strict_repeat" else key
                    ]
                )
            for key, v in actual["values"].items():
                expected = target["log_equal"][
                    "repeat_strict_any" if key == "strict_repeat" else key
                ]["mean"]
                np.testing.assert_allclose(
                    v["mean"], expected, rtol=1e-10, atol=1.0e-10
                )
    print(stats["threshold"], stats["count"])
    for f in ["cal", "eval"]:
        for tag, a in stats[f].items():
            print(
                f,
                tag,
                a["frames"],
                a["logs"],
                a["room"],
                a["full_pool_counts"],
                a["chosen_by_other_key"]["delta"],
            )
    Path(sys.argv[1]).write_text(
        json.dumps(stats, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
