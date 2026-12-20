"""Public audit of fresh single trajectories and grouped updates. Standard library only."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parent
steps = [0, 50, 200, 400, 800, 1600]
seeds = [19, 37, 71]
arms = ["iid", "stratified", "mixture", "balanced"]


def close(a, b, tol=2.0e-9):
    assert math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol, (a, b)


def read(name):
    def reject(x):
        raise ValueError(x)

    return json.loads((root / (name + ".json")).read_text(), parse_constant=reject)


def area(y):
    assert len(y) == 6
    return (
        sum((x1 - x0) * (y1 + y0) for x0, x1, y0, y1 in zip(steps, steps[1:], y, y[1:]))
        / 3200.0
    )


def manifest():
    seen = set()
    for line in (root / "files.sha256").read_text().splitlines():
        h, s = line.split("  ", 1)
        assert not Path(s).is_absolute() and ".." not in Path(s).parts and s not in seen
        seen.add(s)
        assert hashlib.sha256((root / s).read_bytes()).hexdigest() == h, s
    assert seen == {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.name != "files.sha256" and "__pycache__" not in p.parts
    }
    return len(seen)


def training(data):
    cfg = data["config"]
    assert (
        cfg["arms"] == arms
        and cfg["checkpoints"] == steps
        and cfg["seeds"] == seeds
        and cfg["sampler"] == "fresh"
    )
    assert (
        cfg["group"] == cfg["batch"] == 16
        and cfg["rate"] == 0.1
        and cfg["train"] == 570
        and cfg["steps"] == 1600
    )
    assert cfg["baseline"] == 0.7 or (
        cfg["baseline"] == "within_group" and cfg["epsilon"] == 1.0e-4
    )
    t = data["totals"]
    assert (
        t["slots"] == 4915200
        and t["queries_per_arm"] == 1228800
        and t["reads"] == 76800
    )
    assert len(data["seeds"]) == 3
    rows = list(data["seeds"].values())
    assert [r["seed"] for r in rows] == seeds
    assert (
        len({digest for r in rows for digest in r["files"] if len(digest) == 64}) == 192
    )
    assert all(len(h) == 64 for h in cfg["script"].values())
    for k in ("wall", "slots", "reads"):
        close(t[k], sum(r[k] for r in rows))
    for k, kk, n in [("seconds", "seconds", 2), ("checks", "check_counts", 4)]:
        for i in range(n):
            close(t[k][i], sum(r[kk][i] for r in rows))
    for key, val in t["max_cpu_error"].items():
        close(val, max(r["errors"][key] for r in rows))
        assert 0 <= val <= 3.0e-6
    for r in rows:
        assert (
            r["steps"] == 1600
            and r["slots"] == 1638400
            and r["reads"] == 25600
            and r["clipping"] is False
        )
        rr = r["redo"]
        assert (
            rr["checked"] == rr["fallback_count"] == r["check_counts"][2]
            and rr["poses"] == 64 * rr["checked"]
        )
        assert rr["max_used_score_error"] <= 1.0e-6 and r["scalar_max"] < 2.0e-5
        assert max(max(row[1:]) for row in r["replay_generation"]) < 0.001
        for a in arms:
            x = r["updates"]["1-1600"][a]
            assert (
                1 - 1.0e-8 <= x["ESS"] <= 16 + 1.0e-8
                and 0 <= x["zero"] <= x["constant"] <= 1
            )
            assert 0 <= x["match90"] <= x["feasible_labels"] <= 8
            assert (
                0 <= x["raw_R"] <= x["F"] + 1.0e-6 and x["max_R"] + 1.0e-8 >= x["raw_R"]
            )
            assert 0 <= x["updated_outside_20"] <= 1 and x["KL_base"] >= -1.0e-8
            if a in arms[:2]:
                close(x["ESS"], 16)
                close(x["iw_R"], x["raw_R"])
            for k, v in x.items():
                if k.startswith("cos_"):
                    continue
                close(
                    v,
                    sum(
                        (f - i) * r["updates"][f"{i + 1}-{f}"][a][k]
                        for i, f in zip(steps, steps[1:])
                    )
                    / 1600.0,
                )
    for window, metric in data["mean_of_seeds"].items():
        for a in arms:
            for k, v in metric[a].items():
                vals = [r["updates"][window][a][k] for r in rows]
                if None in vals:
                    assert v is None
                else:
                    close(v, mean(vals))


def panel(data, sub, n, group, fresh):
    assert (
        data["seeds"] == seeds
        and data["steps"] == steps
        and data["frames"] == n
        and data["logs"] == group
    )
    assert data["bootstrap"] == 10000 and list(data["arms"]) == arms
    for a, d in data["arms"].items():
        if fresh:
            for seed in seeds:
                for ref, row in data["changes"][a][str(seed)].items():
                    assert (
                        0 <= row["switched"] <= n
                        and row["better"] + row["worse"] + row["tie"] == n
                    )
                    assert (
                        row["winner_gt02"] <= row["better"]
                        and row["loss_gt02"] <= row["worse"]
                    )
                    if a == "iid" and ref == "iid":
                        assert row["switched"] == row["better"] == row["worse"] == 0
        for k, curve in d["log_equal"].items():
            iid = data["arms"]["iid"]["log_equal"][k]
            close(curve[0], iid[0], 1.0e-5)
            for j in range(len(steps)):
                close(curve[j], mean(d["per_seed"][str(s)][k][j] for s in seeds))
                if k != "kl":
                    assert -1.0e-6 <= curve[j] <= 1.000001
            close(area(d["frame_equal"][k]), d["auc_frame"][k])
            for seed, val in zip(seeds, d["auc_seeds"][k]):
                close(area(d["per_seed"][str(seed)][k]), val)
            for cat, v, ref in [
                ("last", curve[-1], iid[-1]),
                ("area", area(curve), area(iid)),
            ]:
                for end, value in [
                    ("", v),
                    ("_minus_initial", v - curve[0]),
                    ("_minus_iid", v - ref),
                ]:
                    item = d[cat + end][k]
                    close(item["mean"], value)
                    assert (
                        math.isfinite(item["low"])
                        and math.isfinite(item["high"])
                        and item["low"] <= item["high"]
                    )
        for phase, v in sub[a].items():
            assert v == d[phase]["R"]
        for r, f in zip(d["log_equal"]["R"], d["log_equal"]["F"]):
            assert r <= f + 1.0e-6


def study(panel, n, logs):
    assert (
        panel["steps"] == steps
        and panel["seeds"] == seeds
        and panel["bootstrap"] == 10000
    )
    assert (
        panel["frames"] == n and panel["logs"] == logs and list(panel["arms"]) == arms
    )
    for arm, x in panel["arms"].items():
        for k, v in x["log_equal"].items():
            other = panel["arms"]["iid"]["log_equal"][k]
            for i in range(6):
                close(v[i], mean(x["per_seed"][str(s)][k][i] for s in seeds))
            for field, observed, baseline in [
                ("last", v[-1], other[-1]),
                ("area", area(v), area(other)),
            ]:
                for tag, b in [
                    ("", 0),
                    ("_minus_iid", baseline),
                    ("_minus_initial", v[0]),
                ]:
                    info = x[field + tag][k]
                    close(info["mean"], observed - b)
                    assert info["low"] <= info["high"]
        curve = x["log_equal"]
        for i in range(6):
            close(12 * curve["R"][i], 7 * curve["F"][i] + 5 * curve["FP"][i], 2e-6)
        if "end_difference_by_key" in panel:
            report = panel["end_difference_by_key"][arm]
            keys = report["values"]
            assert len(keys) == 32 and sum(v > 0 for v in keys) == report["positive"]
            for k, a in [
                ("first", mean(keys[:16])),
                ("second", mean(keys[16:])),
                ("mean", mean(keys)),
                ("sd", stdev(keys)),
            ]:
                close(report[k], a)
            close(mean(keys), x["last_minus_initial"]["R"]["mean"])


def verify_source(row, n):
    assert row["frames"] == n and row["keys"] == list(range(805001, 805033))
    assert row["calls"] == 256 * n == row["original"]["calls"]
    assert row["file"] == row["original"]["file"]
    assert row["replay"]["sha"] == row["original"]["hashes"]["scenes"]
    assert not any(row["original"]["counts"][1:]) and not row["original"]["bad"]
    assert max(row["original"]["max_abs"]) <= 1e-6 and row["single_max"] < 0.001
    assert row["score_single_max"] < 2e-6
    return row["calls"]


def repeated():
    curves = read("baseline_curves")
    assert read("training")["config"]["minimum"] == 0.2
    assert read("training")["config"]["stream"] == 802103
    for k in ("train_pairs.py", "relative.py"):
        assert (
            hashlib.sha256((root / "code" / k).read_bytes()).hexdigest()
            == read("training")["config"]["script"][k]
        )
    for fold, n, logs in [("cal", 167, 23), ("eval", 263, 41)]:
        source = read("expectation/" + fold + "-source")
        verify_source(source, n)
        assert curves[fold]["bank"] == source["file"]
        for mode in ("top1", "soft"):
            key = fold + "-" + mode
            ref = curves[key]["repeated"]
            new = read("expectation/" + fold + "-bounded-" + mode)
            change = read("expectation/" + fold + "-delta-" + mode)
            study(new, n, logs)
            study(change, n, logs)
            assert len(ref["digest"]) == 64
            for arm in arms:
                for k, v in ref[arm].items():
                    for i, x in enumerate(v):
                        a = new["arms"][arm]["log_equal"][k][i]
                        b = change["arms"][arm]["log_equal"][k][i]
                        close(a - b, x)
                for i in range(6):
                    metric_row = new["arms"][arm]["log_equal"]
                    assert (
                        0
                        <= metric_row["match90"][i]
                        <= metric_row["R90"][i] + 1e-8
                        <= metric_row["R80"][i] + 2e-8
                        <= metric_row["F"][i] + 3e-8
                    )
                    assert 0 <= metric_row["match"][i] <= metric_row["F"][i] + 1e-8
                    close(change["arms"][arm]["log_equal"]["R"][0], 0)
    print("PASS 110080 reused scores, 32 shared keys and paired contrasts")


def main():
    repeated()
    count = manifest()
    train = read("training")
    training(train)
    m = read("heldout")
    s = read("summary")
    assert s["training"] == train["totals"]
    assert m["folds"]["train"] == dict(frames=570, logs=81)
    total = 0
    for split, n, group in [("cal", 167, 23), ("eval", 263, 41)]:
        t = m[split]
        assert m["folds"][split] == dict(frames=n, logs=group)
        assert t["keys"] == [802041, 802042, 802043] and t["seeds"] == seeds
        assert (
            t["routes"] == ["top1", "soft"]
            and t["steps"] == steps
            and t["arms"] == arms
        )
        assert t["single_calls"] == n * 144 and t["frames"] == n
        total += t["single_calls"]
        assert (
            t["single_max_abs"] < 0.001
            and t["score_single_max_abs"] < 2.1e-6
            and t["max_scalar_error"] < 2.0e-5
        )
        a, b, c = t["same_input_max_abs"]
        assert a < 0.001 and b < 1.0e-5 and c == 0
        for label in ["top1", "soft", "bank-top1", "bank-soft"]:
            panel(
                read(split + "-" + label),
                s["R"][split][label],
                n,
                group,
                "bank" not in label,
            )
    assert total == 61920 == s["held_calls"]
    assert read("math")["gradient_max"] < 1.0e-8
    for split in ["cal", "eval"]:
        for mode in ["top1", "soft"]:
            n = split + "-" + mode
            ref = read("baseline_curves")[n]["direct"]
            this = read(n)
            diff = read(split + "-contrast-" + mode)
            parity = diff["common_requests"]
            assert parity["count"] >= (167 if split == "cal" else 263) * 24
            assert parity["max_coordinate"] < 1e-5 and parity["threshold_flips"] == 0
            assert max(parity["max_component"]) < 1e-6
            assert not any(parity["max_component"][i] for i in (1, 2, 4, 5, 6, 7, 8))
            for a in arms:
                for key in ["last", "area", "last_minus_initial", "area_minus_iid"]:
                    for metric in ["R", "F", "PDMS", "NC"]:
                        old = ref[a][metric]
                        prev = {
                            "last": old[-1],
                            "area": area(old),
                            "last_minus_initial": old[-1] - old[0],
                            "area_minus_iid": area(old) - area(ref["iid"][metric]),
                        }[key]
                        close(
                            diff["arms"][a][key][metric]["mean"],
                            this["arms"][a][key][metric]["mean"] - prev,
                        )
    import runpy

    replay = runpy.run_path(str(root / "code" / "reference_sum.py"))["verify"]
    replay(read("reference"), train, m, root)
    print(
        "PASS",
        count,
        "digests, 192 training blocks, 4915200 training draws, 61920 held draws, all curves and AUC contrasts",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
