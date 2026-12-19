"""Join existing run receipts, training audits and fixed held-out panels. No per-frame data exported."""
import argparse
import math
from pathlib import Path
from statistics import mean
from held_policy import CHECKS, SEEDS, ARMS, KEYS, load_json, write_json, sha

WINDOWS = [f"{a+1}-{b}" for a, b in zip(CHECKS, CHECKS[1:])] + ["1-1600"]


def summary(run, audit, seeds=SEEDS):
    cfg = load_json(run / "config.json")
    assert list(SEEDS) == cfg["seeds"] and list(ARMS) == cfg["arms"]
    assert cfg["checkpoints"] == list(CHECKS) and cfg["sampler"] == "fresh"
    records = {}
    for seed in seeds:
        raw = load_json(audit / f"train-{seed}-1600.json")
        redo = load_json(audit / f"redo-{seed}.json")
        assert (
            raw["seed"] == seed
            and raw["steps"] == 1600
            and list(raw["updates"]) == WINDOWS
        )
        assert raw["slots"] == 1600 * 4 * 16 * 16 and raw["reads"] == 1600 * 16
        assert raw["files"] == [
            part["file"]
            for part in load_json(run / str(seed) / "complete.json")["blocks"]
        ]
        assert len(raw["files"]) == 64 and not raw["clipping"]
        assert redo["checked"] == redo["fallback_count"] == raw["check_counts"][2]
        assert (
            redo["poses"] == 64 * redo["checked"]
            and redo["max_used_score_error"] <= 1.0e-6
        )
        assert all(math.isfinite(e) and e <= 3.0e-6 for e in raw["errors"].values())
        records[str(seed)] = {**raw, "redo": redo}
    avg = {}
    for interval in WINDOWS:
        avg[interval] = {}
        for name in ARMS:
            cols = [r["updates"][interval][name] for r in records.values()]
            assert all(c.keys() == cols[0].keys() for c in cols)
            avg[interval][name] = {
                k: mean(c[k] for c in cols)
                if all(c[k] is not None for c in cols)
                else None
                for k in cols[0]
            }
    sums = {k: sum(v[k] for v in records.values()) for k in ("reads", "slots", "wall")}
    sums["seconds"] = [sum(v["seconds"][i] for v in records.values()) for i in range(2)]
    sums["checks"] = [
        sum(v["check_counts"][i] for v in records.values()) for i in range(4)
    ]
    sums["queries_per_arm"] = sums["slots"] // len(ARMS)
    sums["max_cpu_error"] = {
        k: max(v["errors"][k] for v in records.values())
        for k in records[str(seeds[0])]["errors"]
    }
    return dict(config=cfg, seeds=records, totals=sums, mean_of_seeds=avg)


def collect(run, audit, panels, out):
    out.mkdir(parents=True, exist_ok=True)
    meta = load_json(panels / "heldout.json")
    data = summary(run, audit)
    calls = 0
    by_fold = {}
    for split, frames in [("cal", 167), ("eval", 263)]:
        info = meta[split]
        assert info["keys"] == list(KEYS) and info["frames"] == frames
        assert info["single_calls"] == frames * len(SEEDS) * len(CHECKS) * len(ARMS) * 2
        calls += info["single_calls"]
        by_fold[split] = {}
        for label in ["top1", "soft", "bank-top1", "bank-soft"]:
            key = f"{split}-{label}"
            panel = load_json(panels / (key + ".json"))
            assert (
                panel["frames"] == frames
                and panel["logs"] == meta["folds"][split]["logs"]
            )
            assert panel["seeds"] == list(SEEDS) and panel["steps"] == list(CHECKS)
            assert list(panel["arms"]) == list(ARMS) and panel["bootstrap"] == 10000
            write_json(out / (key + ".json"), panel)
            by_fold[split][label] = {
                k: {
                    p: q[p]["R"]
                    for p in [
                        "last",
                        "area",
                        "last_minus_initial",
                        "last_minus_iid",
                        "area_minus_iid",
                    ]
                }
                for k, q in panel["arms"].items()
            }
    assert calls == 61920
    write_json(out / "training.json", data)
    write_json(out / "heldout.json", meta)
    write_json(
        out / "summary.json", dict(held_calls=calls, training=data["totals"], R=by_fold)
    )
    print("New training calls", data["totals"]["slots"], "single sample calls", calls)
    for arm, r in by_fold["eval"]["top1"].items():
        print(arm, "R", " ".join(f"{x[0]}={100*x[1]['mean']:.3f}" for x in r.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for opt in ["run", "audit", "panels", "out"]:
        ap.add_argument(opt, type=Path)
    options = ap.parse_args()
    collect(**vars(options))
