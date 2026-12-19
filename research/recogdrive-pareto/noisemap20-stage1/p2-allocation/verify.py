"""Public consistency check for allocation, reachability and paired retry contrasts."""
import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
tags = ("D0-D0", "neg-D0", "neg-neg", "High-D0", "High-High")
arms = ("uniform", "top1", "top3", "feedback")


def load(folder, name):
    return json.loads(
        (folder / (name + ".json")).read_text(),
        parse_constant=lambda k: (_ for _ in ()).throw(ValueError(k)),
    )


def close(x, y):
    assert math.isclose(x, y, abs_tol=1e-9), (x, y)


def check(folder):
    record = load(folder, "checks")
    assert set(record) == {"D0", "neg", "High"}
    epoch = int(folder.name)
    assert len(set(v["checkpoint"] for v in record.values())) == 3
    for tag, info in record.items():
        assert info["name"] == tag and info["epoch"] == epoch
        assert info["frames"] == 384 and info["keys"] == [239, 91, 137]
        assert info["world"] == len(info["shards"]) == 8
        assert info["scalar_tests"] == 64
        r = info["checks"]
        assert r["calls"] == 147456 and r["max_abs"] < 1e-6
        assert not any(
            r[k]
            for k in [
                "F_changes",
                "execution_changes",
                "pass_80_changes",
                "pass_90_changes",
            ]
        )
    for fold, n, l in [("cal", 128, 12), ("eval", 256, 13)]:
        stats = {tag: load(folder, fold + "-" + tag) for tag in tags}
        for tag, d in stats.items():
            assert d["seeds"] == [239, 91, 137] and d["scenes"] == n and d["logs"] == l
            assert sum(s["frames"] for s in d["reference"].values()) == n
            trials = d["upper"]
            assert sum(trials[k] for k in ["empty", "room", "saturated"]) == n
            cap = trials["full_pool_counts"]["strict_upper"]
            assert 0 <= cap <= trials["room"] and cap <= min(trials["strict_each_key"])
            for arm in arms:
                levels = d["levels"][arm]
                log = d["arms"][arm]["log_equal"]
                counts = d["arms"][arm]["frame_counts"]
                for k in log:
                    if k in levels:
                        close(log[k]["mean"], levels[k]["mean"])
                assert counts["repeat_strict_any"] <= min(*counts["strict_02"], cap)

                def v(k):
                    return levels[k]["mean"]

                assert (
                    0
                    <= v("matched_classes")
                    <= v("attained_classes")
                    <= v("executed_classes")
                    <= 8
                )
                assert 0 <= v("R") <= v("F") <= 1
                assert v("R") <= v("feasible_best_zero_empty") <= v("full_best") + 1e-9
                if arm in ("top1", "uniform"):
                    close(v("requested_classes"), 1 if arm == "top1" else 8)
            for k, v in d["uniform_minus_top1"].items():
                close(
                    v["mean"],
                    d["levels"]["uniform"][k]["mean"] - d["levels"]["top1"][k]["mean"],
                )
            for k in ("single_PDMS", "single_NC", "single_F", "single_R"):
                for arm in ("top3", "feedback"):
                    # Top-3 largest remainder guarantees the first request has at least one slot.
                    close(d["levels"]["top1"][k]["mean"], d["levels"][arm][k]["mean"])
        for model in ["neg", "High"]:
            a, b = stats[model + "-D0"], stats[model + "-" + model]
            assert (
                a["reference"] == b["reference"]
                and a["levels"]["uniform"] == b["levels"]["uniform"]
            )
        pairs = load(folder, fold + "-pairs")
        assert len(pairs) == 3
        for key, row in pairs.items():
            lhs, rhs = [stats[x + "-D0"] for x in key.split("-")]
            for k, val in row["interaction"].items():
                close(
                    val["mean"],
                    lhs["uniform_minus_top1"][k]["mean"]
                    - rhs["uniform_minus_top1"][k]["mean"],
                )
                close(
                    val["mean"],
                    row["by_arm"]["uniform"][k]["mean"]
                    - row["by_arm"]["top1"][k]["mean"],
                )
                for arm in arms:
                    close(
                        row["by_arm"][arm][k]["mean"],
                        lhs["levels"][arm][k]["mean"] - rhs["levels"][arm][k]["mean"],
                    )
            last = [n, n]
            for ntrials in ("1", "2", "4", "8"):
                q = row["common"][ntrials]
                assert all(0 <= a <= b for a, b in zip(q["risk_by_key"], last))
                last = q["risk_by_key"]
                if not q["logs"]:
                    continue
                assert 0 < q["valid_resamples"] <= 4000
                for m in ("hit", "F", "NC", "R", "delta_best", "improve_02"):
                    for model in ("first", "second"):
                        a = q[m][model]
                        close(
                            a["switch"]["mean"] - a["retry"]["mean"],
                            a["change"]["mean"],
                        )
                    close(
                        q[m]["interaction"]["mean"],
                        q[m]["first"]["change"]["mean"]
                        - q[m]["second"]["change"]["mean"],
                    )
    print(
        "PASS",
        epoch,
        "three frozen planners, 442368 scored trajectories, two validation strata, three paired contrasts",
    )


if __name__ == "__main__":
    assert __debug__
    seen = set()
    for line in (root / "files.sha256").read_text().splitlines():
        h, n = line.split("  ", 1)
        assert n not in seen and not Path(n).is_absolute() and ".." not in Path(n).parts
        seen.add(n)
        assert hashlib.sha256((root / n).read_bytes()).hexdigest() == h, n
    assert seen == {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.name != "files.sha256" and "__pycache__" not in p.parts
    }
    folders = [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    assert folders
    for folder in folders:
        check(folder)
