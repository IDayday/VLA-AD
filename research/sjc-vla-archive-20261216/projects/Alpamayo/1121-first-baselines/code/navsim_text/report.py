"""Verify the complete training-side replay and publish its index and summary."""

from collections import Counter
from datetime import datetime
import gzip
from hashlib import sha256
import json
from math import ceil, floor, hypot, isfinite, pi
from pathlib import Path
from statistics import mean

from text_paths import COUNTS, MODEL, NODES, SEED, TASK, WORK, read, retry, write
from watch import POOL


def receipt(item):
    ident, job = item["id"], item["job_id"]
    folder = Path(item["output"])
    record = read(folder / "ACCEPTED.json")
    status = read(POOL / "results" / f"{ident}.json")
    started = read(POOL / "claims" / ident / "STARTED.json")
    if (record["status"], record["id"], record["node"], record["scenes"]) != (
            "accepted", ident, job, item["cases"]):
        raise ValueError(f"Application receipt mismatch for {ident}")
    if (status["status"], status["node"], status["returncode"]) != ("COMPLETE", f"{job}-master-0", 0):
        raise ValueError(f"Pool result mismatch for {ident}")
    if len(set(record["uuids"])) != 16 or len(set(status["allocation"]["devices"])) != 16:
        raise ValueError(f"Incomplete 16-device coverage for {ident}")
    return record, started["time"], status["time"]


def matrix(value, length, dims):
    return len(value) == length and all(len(row) == dims and all(map(isfinite, row)) for row in value)


def audit_record(row, item):
    if (row["split"], row["scene"], row["seed"], row["model"], row["candidate_count"], row["reference"]) != (
            item["split"], item["case"]["token"], SEED, MODEL, 1, item["reference"]):
        raise ValueError(f"Replay identity mismatch at {row['scene']}")
    if row["baseline"] != item["baseline"] or row["baseline"]["score"] != 0:
        raise ValueError(f"Baseline mismatch at {row['scene']}")
    ids, marker = row["continuation_ids"], row["marker_id"]
    prefix, prompt = row["expert_prefix_tokens"], row["prompt_tokens"]
    if (not ids or ids[-1] != marker or ids.count(marker) != 1 or row["marker_offset"] != len(ids) - 1
            or prefix != row["expert_kv_tokens"] or prompt < 1 or prefix - prompt != len(ids)
            or "<|traj_future_start|>" not in row["raw_continuation"]
            or not matrix(row["normalized_actions"], 64, 2) or not matrix(row["trajectory"], 8, 3)):
        raise ValueError(f"Missing or malformed model output at {row['scene']}")
    reference = read(row["reference"])
    pos = reference["seeds"].index(SEED)
    if (reference["token"], reference["model"], reference["candidate_count"]) != (row["scene"], MODEL, 1):
        raise ValueError(f"Original trajectory identity mismatch at {row['scene']}")
    original = reference["plans"][pos]
    flags = row["reference_match"]
    forced = row["forced_action_marker"] == reference["forced_action_token"][pos]
    exact = original == row["trajectory"] and forced
    if (flags["exact"], flags["forced_match"]) != (exact, forced):
        raise ValueError(f"Trajectory comparison mismatch at {row['scene']}")
    differences = [[a - b for a, b in zip(point, ref, strict=True)]
                   for point, ref in zip(row["trajectory"], original, strict=True)]
    xy = max(hypot(dx, dy) for dx, dy, _ in differences)
    yaw = max(abs((a + pi) % (2 * pi) - pi) for _, _, a in differences)
    if abs(xy - flags["xy_m"]) > 1e-9 or abs(yaw - flags["heading_rad"]) > 1e-9:
        raise ValueError(f"Trajectory delta differs at {row['scene']}")


def platform_utilization(job, start, stop):
    start_epoch = datetime.fromisoformat(start).timestamp()
    stop_epoch = datetime.fromisoformat(stop).timestamp()
    ends = range((ceil(start_epoch / 60) + 1) * 60, floor(stop_epoch / 60) * 60 + 1, 60)
    path = WORK / "utilization/services/lifetime/jobs" / job / "points.json.gz"
    points = dict(json.loads(gzip.decompress(retry(path.read_bytes)))["points"]) if path.is_file() else {}
    values = [points[end] for end in ends if end in points]
    return {"node": job, "start": start, "stop": stop, "minutes": len(ends), "observed": len(values),
            "average_percent": mean(values) if values else None, "path": str(path) if points else None}


def verify():
    pop = read(WORK / "population.json")
    sub = read(WORK / "submission.json")
    if (pop["model"], pop["seed"], pop["counts"]) != (MODEL, SEED, COUNTS):
        raise ValueError("Unexpected cohort contract")
    for source in pop["sources"].values():
        if sha256(retry(Path(source["path"]).read_bytes)).hexdigest() != source["sha256"]:
            raise ValueError("An original scoring CSV changed")
    cohort = {(item["split"], item["case"]["token"]): item for item in pop["cases"]}
    if len(cohort) != len(pop["cases"]) or Counter(split for split, _ in cohort) != COUNTS:
        raise ValueError("Unexpected original split or duplicated scene")
    dsw = read(WORK / "dsw/artifacts/ACCEPTED.json")
    if (dsw["status"], dsw["scenes"], dsw["with_text"], dsw["exact"]) != ("accepted", 5, 5, 5):
        raise ValueError("DSW receipt absent")
    totals = {split: Counter() for split in COUNTS}
    failures = {split: Counter() for split in COUNTS}
    index, examples, utilization, readbacks = [], {}, [], []
    seen, uuids = set(), set()
    for gate, item in zip(sub["gates"], sub["formal"], strict=True):
        accepted, _, _ = receipt(gate)
        if accepted["exact"] != 32:
            raise ValueError(f"16-card gate trajectory parity failed: {gate['id']}")
        accepted, start, stop = receipt(item)
        if uuids.intersection(accepted["uuids"]):
            raise ValueError("Formal jobs did not use two distinct physical rosters")
        uuids.update(accepted["uuids"])
        utilization.append(platform_utilization(item["job_id"], start, stop))
        readbacks.append(accepted)
        plan = read(item["plan"])
        if (plan["ranks"], plan["job_id"], plan["seed"], plan["model"], len(plan["cases"])) != (
                16, item["job_id"], SEED, MODEL, item["cases"]):
            raise ValueError(f"Unexpected formal plan {item['id']}")
        for rank in range(plan["ranks"]):
            rank_root = Path(item["output"]) / f"rank-{rank:02}/predictions"
            rank_cases = plan["cases"][rank::plan["ranks"]]
            if len(list(rank_root.glob("[0-9]" * 6 + ".json"))) != len(rank_cases):
                raise ValueError(f"Unexpected output count for {item['id']} rank {rank}")
            per_rank = Counter()
            for offset, case in enumerate(rank_cases):
                path = rank_root / f"{offset:06}.json"
                row = read(path)
                audit_record(row, case)
                split, token = row["split"], row["scene"]
                key = (split, token)
                if key in seen or cohort.get(key) != case:
                    raise ValueError(f"Duplicate or extra scene {key}")
                seen.add(key)
                flags = row["reference_match"]
                present = bool(row["reasoning_text"].strip())
                counters = Counter(all=1, exact=flags["exact"], text=present,
                                   paired_text=flags["exact"] and present, meta=bool(row["meta_action"].strip()),
                                   forced=row["forced_action_marker"])
                per_rank.update(counters)
                totals[split].update(counters)
                failures[split].update(row["baseline"]["failed_metrics"])
                relative = str(path.relative_to(TASK))
                index.append({"split": split, "scene": token, "seed": SEED,
                              "failure_metrics": row["baseline"]["failed_metrics"],
                              "trajectory_exact": flags["exact"], "text_present": present,
                              "reasoning_text": row["reasoning_text"], "meta_action": row["meta_action"],
                              "forced_action_marker": row["forced_action_marker"], "record": relative})
                if present and flags["exact"] and split not in examples:
                    examples[split] = {"scene": token, "record": relative, "text": row["reasoning_text"],
                                       "navigation": row["navigation"]}
            rank_receipt = read(rank_root / "ACCEPTED.json")
            if (rank_receipt["status"], rank_receipt["scenes"], rank_receipt["exact"], rank_receipt["with_text"]) != (
                    "accepted", per_rank["all"], per_rank["exact"], per_rank["text"]):
                raise ValueError(f"Rank count mismatch at {rank_root}")
    if seen != cohort.keys() or tuple(item["node"] for item in readbacks) != NODES:
        raise ValueError("The replay does not cover the planned scenes and nodes")
    total = sum(totals.values(), Counter())
    for field, key in (("scenes", "all"), ("exact", "exact"), ("with_text", "text")):
        if sum(item[field] for item in readbacks) != total[key]:
            raise ValueError(f"Aggregate receipt mismatch: {field}")
    summary = {"model": MODEL, "seed": SEED, "splits": {k: dict(v) for k, v in totals.items()},
               "total": {k: total[k] for k in ("all", "exact", "text", "paired_text", "meta", "forced")},
               "zero_score_failure_metrics": failures, "physical_devices": len(uuids),
               "utilization": utilization, "examples": examples}
    return summary, sorted(index, key=lambda row: (row["split"], row["scene"]))


def publish(summary, index):
    write(WORK / "summary.json", summary)
    encoded = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in index)
    save(WORK / "index.jsonl", encoded)
    print(json.dumps(summary["total"], ensure_ascii=False), flush=True)


def save(path, text):
    temp = path.with_name(f".{path.name}.tmp")
    retry(lambda: temp.write_text(text, encoding="utf-8"))
    retry(lambda: temp.replace(path))


if __name__ == "__main__":
    publish(*verify())
