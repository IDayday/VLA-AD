"""Freeze failed Edge scenes and exact first-batch trajectory references."""

import csv
import hashlib
from pathlib import Path

from text_paths import BASELINE, COUNTS, MODEL, SEED, WORK, freeze, read, retry


HARD_METRICS = ("no_at_fault_collisions", "drivable_area_compliance",
                "driving_direction_compliance", "traffic_light_compliance")


def prepare():
    scores = BASELINE / "summary/v2" / MODEL
    failed, sources = {}, {}
    for split, count in COUNTS.items():
        path = scores / f"{split}-{SEED}.csv"
        raw = retry(path.read_bytes)
        sources[split] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
        rows = {}
        for row in csv.DictReader(raw.decode().splitlines()):
            if float(row["score"]) == 0.0:
                metrics = {key: float(row[key]) for key in HARD_METRICS}
                hard_failures = [key for key, value in metrics.items() if value == 0.0]
                if not hard_failures or row["model"] != MODEL or int(row["seed"]) != SEED:
                    raise ValueError(f"Invalid hard-failure row: {row['token']}")
                rows[row["token"]] = {"score": 0.0, "hard_metrics": metrics, "failed_metrics": hard_failures}
        if len(rows) != count:
            raise ValueError(f"Unexpected {split} failure count")
        failed[split] = rows

    population = []
    submission = BASELINE / "submission-r2.json"
    for job in read(submission)["jobs"]:
        if job["mode"] != "infer" or "-edge-single-" not in job["id"]:
            continue
        plan, output = read(job["plan"]), Path(job["output"])
        split, ranks = plan["split"], plan["ranks"]
        if split not in failed:
            continue
        if plan["model"] != MODEL or SEED not in plan["seeds"] or read(output / "ACCEPTED.json")["status"] != "accepted":
            raise ValueError(f"First-batch scientific receipt absent for {job['id']}")
        for index, case in enumerate(plan["cases"]):
            if case["token"] not in failed[split]:
                continue
            rank, offset = index % ranks, index // ranks
            trace = output / f"rank-{rank:02}" / "predictions" / f"{offset:06}.json"
            if not trace.is_file():
                raise FileNotFoundError(trace)
            row = failed[split].pop(case["token"])
            population.append({"split": split, "case": case, "reference": str(trace), "baseline": row})
    if any(failed.values()) or len(population) != sum(COUNTS.values()):
        raise ValueError("Unmatched first-batch scene identities")
    freeze(WORK / "population.json", {"model": MODEL, "seed": SEED, "counts": COUNTS,
                                      "sources": sources, "cases": population})
    train = [row for row in population if row["split"] == "TRAIN"]
    tune = [row for row in population if row["split"] == "TUNE"]
    smoke = [train[0], train[len(train)//2], train[-1], tune[0], tune[-1]]
    freeze(WORK / "dsw/plan.json", {"id": "dsw", "model": MODEL, "seed": SEED, "ranks": 1, "cases": smoke})
    print(f"{len(population)} hard failures, {len(smoke)} real DSW samples", flush=True)


if __name__ == "__main__":
    prepare()
