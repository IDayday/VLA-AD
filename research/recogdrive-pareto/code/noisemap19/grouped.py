"""Reduce private target-level data to numeric sums by anonymous source session."""

import csv, gzip
from pathlib import Path
from collections import defaultdict


def aggregate(src, out):
    def table(name):
        with gzip.open(src / (name + ".csv.gz"), "rt") as f:
            return list(csv.DictReader(f))

    def group(rows, fields, update, file):
        keys = sorted(set(r["log"].rsplit("_", 2)[0] for r in rows))
        ids = {k: i for i, k in enumerate(keys)}
        groups = defaultdict(lambda: defaultdict(float))
        for r in rows:
            g = ids[r["log"].rsplit("_", 2)[0]]
            k = (g,) + tuple(r[f] for f in fields)
            update(groups[k], r)
        cols = sorted(set().union(*(set(v) for v in groups.values())))
        with (out / file).open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["session"] + fields + cols)
            for k, v in sorted(groups.items()):
                w.writerow([*k, *[format(v[col], ".12g") for col in cols]])

    def target(v, r):
        if r["grade5"] != "1":
            return
        v["n"] += 1
        geom = int(r["e1_geom"])
        inv = int(r["inv_geom"])
        v["pre"] += geom
        v["inv"] += inv
        if int(r["lane_progress_timing"]) >= 0:
            v["known"] += 1
            v["pre_mode"] += int(r["e1_mode"])
            v["inv_mode"] += int(r["inv_mode"])
        if inv:
            for key in ["random_025", "grad_025", "random_1", "grad_1"]:
                v[key] += float(r[key])
            if not geom:
                v["saved"] += 1
                for k in ("native_control", "native_baseline"):
                    hits = round(16 * float(r[k]))
                    v[k] += hits
                    v[k + "_any"] += int(hits > 0)

    group(table("targets"), ["actor", "bank"], target, "target_sums.csv")

    def random(v, r):
        v["n"] += 1
        for key in (
            "native",
            "init_ade",
            "later_ade",
            "many",
            "det",
            "max64",
            "modes64",
        ):
            v[key] += float({"True": 1, "False": 0}.get(r[key], r[key]))

    group(table("random"), ["actor"], random, "random_sums.csv")

    def control(v, r):
        if r["eligible"] != "1":
            return
        v["n"] += 1
        for key in ("ade", "hit", "score", "passes", "margin"):
            v[key] += float(r[key])
        if r["known"] == "1":
            v["known"] += 1
            v["semantic"] += float(r["semantic"])

    for name in ("ctrl1", "ctrl2"):
        group(table(name), ["arm"], control, name + "_sums.csv")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    aggregate(root, root)
