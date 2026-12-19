"""Aggregate the measured overlap windows in this run. Do not assume they generalize."""
import json, os
import numpy as np
from pathlib import Path

p = Path(os.environ["P1"])


def rows(f):
    return [json.loads(x) for x in f.read_text().splitlines()]


telemetry = rows(p.parent / "gpu-a.jsonl")


def summarize(a, b):
    s = [x for x in telemetry if a <= x["sec"] < b]
    return dict(
        snapshots=len(s),
        devices=16,
        mean_util_percent=float(np.mean([x["util"] for x in s])),
        mean_used_MiB=float(np.mean([x["mem"] for x in s])),
    )


def timing(run, l, h):
    s = rows(p / "formal" / run / "progress.jsonl")
    return [
        x["interval"]
        for x in s
        if x["phase"] == "train" and x["updates"] == 100 and l <= x["step"] <= h
    ]


def rate(times):
    return sum(12800 / np.median(x) for x in times.values()) / 16


base = {r: timing(r, 200, 600) for r in ["B-19", "D0-19"]}
two = {r: timing(r, 1500, 1900) for r in base}
two.update({r: timing(r, 200, 500) for r in ["D10-19", "neg-19"]})
report = dict(
    single=summarize(1797696380, 1797696420),
    single_and_eval=summarize(1797696430, 1797696482),
    dual=summarize(1797696600, 1797696800),
    single_100_steps_s=base,
    dual_100_steps_s=two,
    single_rows_s_card=rate(base),
    dual_rows_s_card=rate(two),
    relative_throughput=rate(two) / rate(base),
)
print(json.dumps(report, indent=2))
