"""Collect the two D0 runs only, without copying private rows or weights."""
import argparse
import os
from pathlib import Path
import json
from primary import save, read, path, root, sha
from comparison import qroot


def collect(dest, steps):
    e = steps[-1]
    mat = qroot / "matched" / str(e)
    x = read(mat / "verified.json")
    for tag in ["full", "high"]:
        assert x[tag]["epoch"] == e and x[tag]["step"] == 665 * e
    for child in [
        "summary",
        "full-report",
        "high-report",
        "retention",
        "train",
        "table",
        "verified",
    ]:
        save(dest, child, read(mat / (child + ".json")))
    sens = {}
    for tag, d in [("full", path("D0", 19, e)), ("high", qroot / f"curves/{e}/D0-19")]:
        sens[tag] = read(d / "sensitivity.json")
    save(dest, "sensitivity", sens)
    tab = qroot / "diagnosis"
    history = {}
    for prev in steps:
        old = qroot / "matched" / str(prev)
        c = read(old / "summary.json")
        a = read(old / "retention.json")
        history[prev] = {}
        for k in ["natural", "turn"]:
            m = c[k]
            history[prev][k] = {}
            for tag in ("full", "high", "high_minus_full"):
                history[prev][k][tag] = {
                    field: m[tag][field]
                    for field in (
                        "PDMS",
                        "progress",
                        "F",
                        "NC",
                        "DAC",
                        "TTC",
                        "F_and_PDMS_atleast80",
                        "F_and_PDMS_below80",
                        "progress_loss",
                        "gate_loss",
                        "ttc_loss",
                        "both_correct",
                        "stable_pair",
                        "0-64-classes",
                        "0-64-F",
                    )
                }
                history[prev][k][tag]["correct_F_80"] = a[k]["all"][tag]["correct_F_80"]
        save(dest, "cross-e" + str(prev), read(tab / str(prev) / "decomposition.json"))
    save(dest, "history", history)
    save(dest, "exposure", read(tab / str(e) / "exposure.json"))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("out", type=Path)
    arg.add_argument("epochs", type=int, nargs="+")
    args = arg.parse_args()
    assert sorted(set(args.epochs)) == args.epochs
    args.out.mkdir(exist_ok=True, parents=True)
    collect(args.out, args.epochs)
