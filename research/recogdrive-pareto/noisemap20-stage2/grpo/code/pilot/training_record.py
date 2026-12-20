"""Recompute budgets, checkpoint digests, training diagnostics and cost from completed logs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as fp:
        for block in iter(lambda: fp.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def summarize(folder, arm, out):
    src = folder / "train" / arm
    cfg = read(src / "config.json")
    end = read(src / "complete.json")
    assert cfg["arm"] == arm and cfg["epoch"] == 50
    assert cfg["steps"] == end["step"] and cfg["draws"] == cfg["steps"] * 1024
    assert cfg["global_batch"] == 64 and cfg["group"] == 16
    assert end["optimizer"] == sha(src / "rolling.pt")
    assert end["frozen"] == cfg["frozen"]
    records = []
    fields = [
        "step",
        "loss",
        "policy_loss",
        "bc",
        "kl",
        "grad",
        "V1",
        "F",
        "R",
        "progress",
        "gate",
        "gate_not_F",
        "positive",
        "positive_not_F",
        "no_signal",
        "low_std",
        "reward",
        "adv_std",
        "wait",
        "seconds",
        "gib",
        "graph",
        "paired",
        "fallback",
    ]
    if arm not in ("A", "B"):
        fields += ["M", "positive_M"]
    if "rehearsal" in cfg:
        fields += ["sft_loss", "rl_grad", "sft_grad", "cosine", "sft_seconds"]
    summary = {}
    for k in range(1, end["step"] + 1):
        o = read(src / f"metrics{k:03}.json")
        assert o["step"] == k and o["arm"] == arm and o["epoch"] == 0
        assert all(math.isfinite(v) for v in o.values() if isinstance(v, float))
        assert abs(o["loss"] - o["policy_loss"] - 0.1 * o["bc"] - 0.02 * o["kl"]) < 1e-6
        assert 0 <= o["positive_not_F"] <= o["positive"] <= 1
        assert 0 <= o["gate_not_F"] <= o["gate"] <= 1
        assert 0 <= o["R"] <= o["F"] + 1e-6 and o["R"] <= o["V1"] + 1e-6
        if "M" in fields:
            assert 0 <= o["M"] <= o["F"]
            assert 0 <= o["positive_M"] + o["positive_not_F"] <= o["positive"] + 1e-5
        assert ("sft_loss" in o) == ("rehearsal" in cfg and k % 4 == 0)
        if "sft_loss" in o:
            a, b, c = o["rl_grad"], o["sft_grad"], o["cosine"]
            assert abs(a * a + b * b + 2 * a * b * c - o["grad"] ** 2) < 3e-4 * max(
                1.0, o["grad"] ** 2
            )
        records.append({f: o[f] for f in fields if f in o})
        if k not in (32, 64, 128, 160, 192):
            continue
        assert o["weights"] == sha(src / f"step{k}.ckpt")
        means = {
            f: mean(r[f] for r in records if f in r)
            for f in fields
            if f not in ("step", "paired", "fallback", "graph")
        }
        means["positive_bad_share"] = means["positive_not_F"] / means["positive"]
        means["gate_bad_share"] = means["gate_not_F"] / means["gate"]
        if "positive_M" in means:
            means["positive_M_share"] = means["positive_M"] / means["positive"]
        extra = k // 4 * 16 if "rehearsal" in cfg else 0
        summary[k] = dict(
            mean=means,
            weights=o["weights"],
            rl_calls=k * 64 * 16,
            selector_calls=32768 if arm == "VR" else 0,
            teacher_draws=k * 64,
            extra_labels=extra,
            actor_draw_steps=k * 64 * 16 * 5,
            teacher_draw_steps=k * 64 * 5,
            actor_grad_steps=k * 64 * 17 * 5,
            frozen_kl_steps=k * 64 * 16 * 5,
            wall_seconds=sum(r["seconds"] for r in records),
            wait_seconds=sum(r["wait"] for r in records),
            p50_seconds=median(r["seconds"] for r in records),
            max_gib=max(r["gib"] for r in records),
            paired=o["paired"],
            fallback=o["fallback"],
        )
        if k == 128:
            q = means
            print(
                arm,
                "128",
                *[
                    round(q[x] * 100, 2)
                    for x in (
                        "positive_bad_share",
                        "gate_bad_share",
                        "no_signal",
                        "low_std",
                    )
                ],
                "wait",
                round(q["wait"], 2),
            )
    assert end["final"] == summary[end["step"]]["weights"]
    out.mkdir(exist_ok=True, parents=True)
    table = out / (arm + ".csv")
    with table.open("w", newline="") as f:
        c = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        c.writeheader()
        c.writerows(records)
    result = dict(config=cfg, finish=end, aggregate=summary, curve=sha(table))
    (out / (arm + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("arms", nargs="+")
    args = p.parse_args()
    for m in args.arms:
        summarize(args.root, m, args.dest)
