"""Check fixed-key transitions and independent repeated within-request dispersion."""

from pathlib import Path
import argparse
import json
import numpy as np
from controls_g import panel, scored, ci, mask_mean
from summary_h import write
from generator_table import digest
from boundary import geometry
from score_g import check


def repeated(y, control):
    n = len(y)
    ix = np.r_[0:16, 81:145]
    np.testing.assert_array_equal(control[:, ix], np.tile(np.arange(8), (n, 10)))
    x = y[:, ix].reshape(n, 10, 8, 9)
    passed = (x[..., 7] > 0) & (x[..., 8] == np.arange(8))
    score = x[..., 0]

    def split(p, s):
        best = np.where(p, s, -1).max(1)
        worst = np.where(p, s, 2).min(1)
        return dict(
            matched=p.any(1),
            at_least_two=p.sum(1) >= 2,
            range10=(best - worst) >= 0.10,
            low_high=(best >= 0.90) & (worst < 0.80),
            high=best >= 0.90,
            low=worst < 0.80,
        )

    one = split(passed[:, ::2], score[:, ::2])
    two = split(passed[:, 1::2], score[:, 1::2])
    both = split(passed, score)
    return {
        f"{tag}_{k}": x
        for k in one
        for tag, x in (
            ("a", one[k]),
            ("b", two[k]),
            ("both", one[k] & two[k]),
            ("ten", both[k]),
        )
    }


def read(root, j, a, arm, e):
    n = len(a["logs"])
    d = scored(root, j, a, arm, e)
    folder = root / f"g19/eval/{e}/{arm}"
    y = d["y"]
    z = dict(repeated=repeated(y, a["control"]))
    if e == 50:
        return z
    p, direct = check(folder, j, a, d["meta"]["weights"], 8, False)
    with np.load(folder / f"score-{j}.npz") as src:
        assert (
            digest(np.concatenate([p, direct.reshape(n, -1, 8, 3)], 1)) == src["source"]
        )
    z.update(
        y=y[:, :16].reshape(n, 2, 8, 9).astype(float),
        near=d["near"][:, :16].reshape(n, 2, 8).astype(bool),
        plan=geometry(p[:, :16]).reshape(n, 2, 8, 5),
        tracked=d["geo"][:, :16].reshape(n, 2, 8, 5).astype(float),
    )
    return z


def arrays(q):
    s = q["y"][..., 0]
    f = q["y"][..., 7] > 0
    h = q["y"][..., 8] == np.arange(8)
    m = f & h
    return s, f, h, m


def shifts(x, y):
    s0, f0, h0, w0 = arrays(x)
    s1, f1, h1, w1 = arrays(y)
    common = w0 & w1
    gain = ~w0 & w1
    loss = w0 & ~w1
    out = dict(
        common=common,
        gain=gain,
        loss=loss,
        neither=~w0 & ~w1,
        FH=w1.astype(float) - w0,
        FHS=s1 * w1 - s0 * w0,
        matched90=(s1 >= 0.90) * w1.astype(float) - (s0 >= 0.90) * w0,
    )
    for label, t0, t1 in (
        ("FHS", s0, s1),
        ("matched90", (s0 >= 0.9).astype(float), (s1 >= 0.9).astype(float)),
    ):
        out[label + "_common"] = common * (t1 - t0)
        out[label + "_gain"] = gain * t1
        out[label + "_loss"] = -(loss * t0)
        np.testing.assert_allclose(
            out[label], sum(out[label + "_" + k] for k in ("common", "gain", "loss"))
        )
    for name, flag, d, f, h in (("loss", loss, y, f1, h1), ("gain", gain, x, f0, h0)):
        causes = dict(only_pass_fail=~f & h, only_hit_fail=f & ~h, both_fail=~f & ~h)
        assert np.array_equal(sum(flag & t for t in causes.values()), flag)
        out.update({name + "_" + k: t & flag for k, t in causes.items()})
        hit_plan = d["plan"][..., 4] == np.arange(8)
        miss = flag & ~h
        out.update(
            {
                name + "_" + k: v
                for k, v in dict(
                    miss=miss,
                    miss_already=miss & ~hit_plan,
                    miss_tracking=miss & hit_plan,
                    miss_near=miss & d["near"],
                    miss_far=miss & ~d["near"],
                ).items()
            }
        )
        failed = d["y"][..., [1, 2, 4, 5, 6]] < 0.999999
        count = failed.sum(-1)
        np.testing.assert_array_equal(count > 0, ~f)
        for i, k in enumerate(("nc", "dac", "ttc", "comfort", "direction")):
            m = flag & failed[..., i]
            out[name + "_trigger_" + k] = m
            out[name + "_allocated_" + k] = m / np.maximum(count, 1)
    return out


def summarize(w, logs, values, raw=False):
    reduced, take = mask_mean(
        {k: (v.mean(1) if v.ndim == 3 else v) for k, v in values.items()}, w
    )
    result = dict(
        frames=int(take.sum()),
        logs=int(len(np.unique(logs[take]))),
        requests=int(w.sum()),
        mean=ci(reduced, logs[take]),
    )
    if raw:
        result["count"] = {k: int((v & w).sum()) for k, v in values.items()}
    return result


def motion(x, y, w, logs, events):
    stats = {}
    for mode in ("plan", "tracked"):
        for i, k in enumerate(["distance", "yaw_deg", "trend", "end_y"]):
            a = x[mode][..., i]
            b = y[mode][..., i]
            delta = b - a
            for item, u in (
                ("start", a),
                ("end", b),
                ("difference", delta),
                ("absolute", abs(delta)),
            ):
                stats[f"{mode}_{k}_{item}"] = u
            stats["tracking_change_" + k] = (
                y["tracked"][..., i] - y["plan"][..., i]
            ) - (x["tracked"][..., i] - x["plan"][..., i])
    data = {}
    for tag in (
        "common",
        "gain",
        "loss",
        "loss_miss_already",
        "loss_miss_tracking",
        "loss_only_pass_fail",
    ):
        mask = events[tag] & w[:, None, :]
        take = mask.any((1, 2))
        if not take.any():
            data[tag] = dict(slots=0)
            continue
        rows = {
            k: ((t * mask).sum((1, 2))[take] / mask.sum((1, 2))[take])
            for k, t in stats.items()
        }
        data[tag] = dict(
            slots=int(mask.sum()),
            frames=int(take.sum()),
            logs=int(len(np.unique(logs[take]))),
            mean=ci(rows, logs[take], scale=1),
        )
    return data


def run(root, e):
    for j in (0, 1):
        a = panel(root, j)
        logs = a["logs"]
        n = len(logs)
        groups = {"all": np.ones((n, 8), bool), "high": a["high"].astype(bool)}
        more = {
            **groups,
            "passed": a["passed"].astype(bool),
            "moving": np.tile(np.arange(8) > 0, (n, 1)),
            "moving_passed": (np.arange(8) > 0) & a["passed"].astype(bool),
        }
        data = {
            k: read(root, j, a, k, 50 if k == "G50" else e)
            for k in ("G50", "G0", "G1", "G2")
        }
        repeated_by_arm = {
            k: {b: summarize(w, logs, d["repeated"], True) for b, w in more.items()}
            for k, d in data.items()
        }
        dest = root / "mechanism" / str(n) / str(e)
        dest.mkdir(parents=True, exist_ok=True)
        write(dest / "repeated.json", repeated_by_arm)
        for i, k in (("G1", "G2"), ("G0", "G1"), ("G0", "G2")):
            tag = k + "-minus-" + i
            events = shifts(data[i], data[k])
            ref = json.loads((root / f"controls/{n}/{e}/{tag}.json").read_bytes())
            result = {}
            for group, w in groups.items():
                entry = summarize(w, logs, events)
                for item in ("FH", "FHS", "matched90"):
                    np.testing.assert_allclose(
                        entry["mean"][item],
                        ref["groups"][group]["single"][item],
                        atol=1e-5,
                    )
                entry["motion"] = motion(data[i], data[k], w, logs, events)
                result[group] = entry
            write(dest / (tag + ".json"), result)
            print(n, e, tag, result["all"]["motion"]["loss"]["slots"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("epoch", type=int, choices=[55, 60])
    args = ap.parse_args()
    run(args.root, args.epoch)
