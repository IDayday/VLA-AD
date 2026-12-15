"""Select one checkpoint per group from the accepted main-seed NAVTEST rounds."""

import argparse
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent.parent / "compute-pool"))
from poollib.common import atomic, read


SEED = 20261122
PRIMARY = {"g1": "pdms", "g2": "pdms", "g5": "epdms", "g2v2": "epdms"}


def selection_path(group):
    return ROOT / "records" / f"benchmark-selected-{group}.json"


def select(group):
    line = read(ROOT / "records/formal-submission.json")[group]
    if len(line["evaluation"]) != 10:
        raise ValueError(f"Expected ten NAVTEST entries for {group}")
    rows = []
    for epoch, entry in enumerate(line["evaluation"], start=1):
        test_path = Path(entry["directory"]) / "accepted.json"
        if not test_path.is_file():
            return None
        assert entry["epoch"] == epoch and entry["seed"] == SEED
        test = read(test_path)
        checkpoint = Path(line["directory"]) / f"epoch-{epoch:02d}"
        proof = read(checkpoint / "accepted.json")
        assert (proof["status"], proof["group"], proof["epoch"], proof["step"]) == (
            "PASS", group, epoch, epoch * 1317)
        assert test["status"] == "PASS" and test["identity"]["state"] == proof["state_sha256"]
        assert test["identity"]["seed"] == SEED and set(test["groups"]) == {group}
        scores = test["groups"][group]
        assert scores["coverage"] == 12146 and all(
            math.isfinite(scores[key]) and 0 <= scores[key] <= 100 for key in ("pdms", "epdms")
        )
        rows.append(dict(epoch=epoch, checkpoint=str(checkpoint), checkpoint_sha256=proof["state_sha256"],
                         navtest_receipt=str(test_path), **scores))
    metric = PRIMARY[group]
    secondary = "epdms" if metric == "pdms" else "pdms"
    best = max(rows, key=lambda row: (row[metric], row[secondary], -row["epoch"]))
    result = dict(status="PASS", group=group, seed=SEED, primary=metric, secondary=secondary, compared=rows, **best)
    path = selection_path(group)
    if path.exists():
        assert read(path) == result
    else:
        atomic(path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="+", choices=tuple(PRIMARY))
    for group in parser.parse_args().group:
        choice = select(group)
        if choice is None:
            print(f"{group}: waiting for ten NAVTEST receipts")
        else:
            print(f"{group}: E{choice['epoch']} {choice['primary']}={choice[choice['primary']]:.6f}")
