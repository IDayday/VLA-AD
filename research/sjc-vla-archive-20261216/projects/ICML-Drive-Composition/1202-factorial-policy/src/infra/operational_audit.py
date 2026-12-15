"""Record this project's compute-pool outcomes and attributed GPU minute samples."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pool_tasks import GROUP, JOB, LOGS, NODE, QUEUE, ROOT, WORKSPACE, load

sys.path.insert(0, str(ROOT / "src"))
from inputs_v1 import file_bytes


OUTPUT = ROOT / "results/infrastructure"
PREFIX = GROUP + "-"
OPEN_STATES = {"QUEUED", "WAITING_DEPENDENCY", "CLAIMED_NOT_STARTED", "RUNNING"}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def seconds(value):
    return datetime.fromisoformat(value).timestamp()


def duration(start, end):
    if start is None or end is None:
        return None
    difference = seconds(end) - seconds(start)
    if difference < 0:
        raise ValueError(f"Receipt time is inverted: {start} to {end}")
    return round(difference, 6)


def resolved(value):
    return ROOT / value.replace("{workspace}", str(WORKSPACE))


def receipt_paths(task):
    name = task["id"].removeprefix(PREFIX)
    argv = task["argv"][4:]
    if "--output" in argv:
        output = resolved(argv[argv.index("--output") + 1])
        if any(word.endswith("/revision.py") for word in argv):
            return [output / "revision-audit.json"]
        if any(word.endswith("/recordings.py") for word in argv):
            receipts = [output / "cluster-effects.json"]
            if "navhard" not in name:
                receipts.append(output / "ec-audit.json")
            return receipts
        return [output / "acceptance.json"]
    if name.startswith("hug"):
        folder = "replay16-a1" if name == "hug16-native-repeat-a1" else argv[-1]
        return [ROOT / "logs/hug" / folder / "acceptance.json"]
    if name.startswith("edge-"):
        index = argv.index("--workers-per-device" if task["resources"]["gpus"] else "--workers")
        filename = "ACCEPTED.json" if task["resources"]["gpus"] else "acceptance.json"
        return [resolved(argv[index - 1]) / filename]
    if name == "public-recog-fit-tune":
        base = ROOT / "results/public_recog/tune-calibration"
        return [base / path for path in ("fit.json", "qwen-matched-fit.json")]
    if name == "public-recog-raw-joint":
        base = ROOT / "results/public_recog/tune-calibration/dlc-joint"
        return [base / split / "acceptance.json" for split in ("TUNE", "TEST")]
    if name == "v2-qwen-test-ec":
        return [resolved(argv[2]) / "ec-audit.json"]
    if name == "v2-qwen-robust-backfill":
        staged = ROOT / "results/v2/robustness-backfill/results/v2"
        return [staged / part / "acceptance.json" for part in (
            "dlc-qwen-test-20261121", "dlc-qwen-test-20261123", "mixed-seeds")]
    if name == "v2-noise-coupling":
        return [ROOT / "results/v2/mixed-seeds/acceptance.json"]
    if "--name" in argv:
        family = "v2" if name.startswith("v2-") else "public_recog"
        return [ROOT / "results" / family / argv[argv.index("--name") + 1] / "acceptance.json"]
    return []


def evidence(path):
    try:
        payload = file_bytes(path)
    except FileNotFoundError:
        return {"path": str(path.relative_to(ROOT)), "state": "absent"}
    value = json.loads(payload)
    state = value.get("status") or ("accepted" if value.get("complete") is True else "unclassified")
    counts = {field: value[field] for field in ("scenes", "episodes", "frames", "groups", "n", "pairs", "predictions", "analysis_units")
              if isinstance(value.get(field), int)}
    return {"path": str(path.relative_to(ROOT)), "state": state, "counts": counts,
            "sha256": sha256(payload).hexdigest()}


def waiting(task):
    dependencies = []
    for prior in task["after"]:
        outcome = load(QUEUE / "results" / f"{prior}.json")
        if outcome is None or outcome["status"] != "COMPLETE":
            dependencies.append(prior)
    missing = []
    for check in task["requires_status"]:
        path = resolved(check["path"])
        result = load(path)
        if result is None or result.get("status") != check["status"]:
            missing.append(str(path))
    return dependencies, missing


def task_snapshot():
    paths = {path.stem: path for path in (QUEUE / "tasks").glob(f"{PREFIX}*.json")}
    archived = {path.stem: path for path in (QUEUE / "archive").rglob(f"{PREFIX}*.json")}
    all_ids = set(paths) | set(archived) | {path.name.removesuffix(".submit.json") for path in LOGS.glob(f"{PREFIX}*.submit.json")}
    rows = []
    for ident in sorted(all_ids):
        entry = paths.get(ident) or archived.get(ident)
        submitted = load(LOGS / f"{ident}.submit.json")
        task = load(entry) if entry else submitted["task"]
        claim = QUEUE / "claims" / ident
        owner = load(claim / "OWNER.json") or {}
        start = load(claim / "STARTED.json") or {}
        end = load(QUEUE / "results" / f"{ident}.json") or load(QUEUE / "invalid" / f"{ident}.json") or {}
        local = (owner.get("instance_id"), owner.get("node"))
        if owner and local != (JOB, NODE):
            state = "WRONG_NODE"
        elif end:
            state = end.get("status", "INVALID")
        elif start:
            state = "RUNNING"
        elif owner or claim.is_dir():
            state = "CLAIMED_NOT_STARTED"
        else:
            state = "QUEUED" if ident in paths else "ARCHIVED" if ident in archived else "MISSING"
        blocked, files = waiting(task) if state == "QUEUED" else ([], [])
        if blocked or files:
            state = "WAITING_DEPENDENCY"
        official = [evidence(path) for path in receipt_paths(task)]
        terminal = end.get("time")
        observed_end = terminal
        row = {"id": ident, "state": state, "priority": task["priority"], **task["resources"],
               "submitted_utc": task["submitted"], "claimed_utc": owner.get("time"),
               "started_utc": start.get("time"), "ended_utc": terminal,
               "queue_seconds": duration(task["submitted"], owner.get("time") or observed_end),
               "run_seconds": duration(start.get("time"), observed_end),
               "allocation_seconds": duration(owner.get("time"), observed_end),
               "board_count": len(owner.get("allocation", {}).get("devices", [])),
               "node": owner.get("node"), "job": owner.get("instance_id"),
               "returncode": end.get("returncode"), "reason": end.get("reason") or end.get("error"),
               "waiting_for_tasks": blocked, "waiting_for_receipts": files,
               "scientific_receipts": official, "progress": load(claim / "PROGRESS.json")}
        row["scientific_state"] = ("accepted" if official and all(r["state"] == "accepted" for r in official)
                                   else "pending" if official else "unspecified")
        rows.append(row)
    captured = stamp()
    for row in rows:
        if row["state"] in OPEN_STATES:
            row["queue_seconds"] = duration(row["submitted_utc"], row["claimed_utc"] or captured)
            row["run_seconds"] = duration(row["started_utc"], captured)
            row["allocation_seconds"] = duration(row["claimed_utc"], captured)
    rows.sort(key=lambda row: (row["submitted_utc"], row["id"]))
    return {"snapshot_utc": captured, "queue_project_group": GROUP, "state_counts": dict(Counter(r["state"] for r in rows)),
            "rows": rows}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def write_tsv(path, rows, fields):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    temporary.replace(path)


def summarize_samples(start, end, points):
    span = end - start
    clipped, clipped_weighted, clean_weighted, clean = 0.0, 0.0, 0.0, 0.0
    for minute_end, value in points.items():
        overlap = min(end, minute_end) - max(start, minute_end - 60)
        if overlap > 0:
            clipped += overlap
            clipped_weighted += overlap * value
        if minute_end - 60 >= start and minute_end <= end:
            clean += 60
            clean_weighted += 60 * value
    complete_minutes = max(0, math.floor(end / 60) - math.ceil(start / 60))
    return {"duration_seconds": span, "complete_minute_seconds": 60 * complete_minutes,
            "clipped_covered_seconds": clipped, "clipped_weighted_percent_seconds": clipped_weighted,
            "isolated_covered_seconds": clean, "isolated_weighted_percent_seconds": clean_weighted}


def rate(num, denominator, factor=1):
    return num * factor / denominator if denominator else None


def scientific_utilization(ledger):
    sys.path.insert(0, str(WORKSPACE / "dlc-gpu-report"))
    from gpu_report.client import Client
    from gpu_report.collect import fetch_metric

    job_windows = []
    for row in ledger["rows"]:
        if row["board_count"] != 16 or row["job"] != JOB or row["node"] != NODE:
            continue
        start, end = row["claimed_utc"], row["ended_utc"] or ledger["snapshot_utc"]
        if seconds(end) > seconds(start):
            job_windows.append((start, end, row))
    job_windows.sort()
    intervals = [{"start": seconds(start), "end": seconds(end)} for start, end, _ in job_windows]
    if any(a["end"] > b["start"] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("Two whole-node allocations overlap in the same queue")
    if not intervals:
        raise ValueError("No 16-card project allocations are available")
    region = os.environ["REGION"]
    client = Client(region)
    job = client.request("pai-dlc", "GetJob", job_id=JOB)
    if job["JobId"] != JOB:
        raise ValueError("Unexpected DLC job identity")
    with TemporaryDirectory(prefix="observed-metrics-", dir=OUTPUT) as tmp:
        temp = Path(tmp)
        (temp / "metrics").mkdir()
        points = fetch_metric(client, {"job": job, "segments": intervals}, temp, region)
    row_metrics = []
    for start, end, row in job_windows:
        summary = summarize_samples(seconds(start), seconds(end), points)
        row_metrics.append({"id": row["id"], "state": row["state"], "start_utc": start, "end_utc": end,
                            **summary, **utilization_rates(summary)})
    total = {name: sum(r[name] for r in row_metrics) for name in summary}
    doc = {"snapshot_utc": ledger["snapshot_utc"], "source": "acs_pai_dlc/JOB_GPU_ACCELERATOR_DUTTY_UTIL",
           "period_seconds": 60, "cloud_job_status": job["Status"], "cloud_start_utc": job.get("GmtRunningTime"),
           "max_running_minutes": job.get("JobMaxRunningTimeMinutes"), "boards": 16,
           "window_start_utc": row_metrics[0]["start_utc"], "window_end_utc": row_metrics[-1]["end_utc"],
           "scope": "time attributable to whole-node research allocations of the registered project group",
           "timestamp_convention": "minute sample at t represents (t-60,t]",
           "isolated_coverage_convention": "only samples entirely inside one 16-PPU research allocation",
           "clipped_estimate_convention": "minutes clipped proportionally to allocation overlap, including partial boundaries",
           "overall": {**total, **utilization_rates(total)}, "rows": row_metrics,
           "minute_samples": [[datetime.fromtimestamp(key, timezone.utc).isoformat(), value]
                              for key, value in sorted(points.items())]}
    write_json(OUTPUT / "scientific-utilization.json", doc)
    fields = ["id", "state", "start_utc", "end_utc", "allocated_gpu_hours", "complete_minute_seconds",
              "isolated_covered_seconds", "isolated_coverage_pct", "isolated_available_coverage_pct",
              "isolated_mean_pct", "mean_lower_pct_given_isolated_samples", "mean_upper_pct_given_isolated_samples",
              "clipped_coverage_pct", "clipped_estimate_pct"]
    write_tsv(OUTPUT / "scientific-utilization.tsv", row_metrics, fields)
    return doc["overall"]


def utilization_rates(summary):
    total = summary["duration_seconds"]
    isolated = summary["isolated_covered_seconds"]
    weighted = summary["isolated_weighted_percent_seconds"]
    clipped = summary["clipped_covered_seconds"]
    return {"allocated_gpu_hours": total * 16 / 3600,
            "isolated_coverage_pct": rate(isolated, total, 100),
            "isolated_available_coverage_pct": rate(isolated, summary["complete_minute_seconds"], 100),
            "isolated_mean_pct": rate(weighted, isolated),
            "mean_lower_pct_given_isolated_samples": rate(weighted, total),
            "mean_upper_pct_given_isolated_samples": rate(weighted + (total - isolated) * 100, total),
            "clipped_coverage_pct": rate(clipped, total, 100),
            "clipped_estimate_pct": rate(summary["clipped_weighted_percent_seconds"], clipped)}


def audit(include_utilization):
    ledger = task_snapshot()
    write_json(OUTPUT / "task-ledger.json", ledger)
    fields = ["id", "state", "scientific_state", "gpus", "cpus", "memory_gb", "priority", "submitted_utc",
              "claimed_utc", "started_utc", "ended_utc", "queue_seconds", "run_seconds", "allocation_seconds",
              "returncode", "reason", "waiting_for_tasks", "waiting_for_receipts", "scientific_receipts"]
    write_tsv(OUTPUT / "task-ledger.tsv", ledger["rows"], fields)
    print(json.dumps({"snapshot_utc": ledger["snapshot_utc"], "task_states": ledger["state_counts"]}), flush=True)
    if include_utilization:
        print(json.dumps(scientific_utilization(ledger)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utilization", action="store_true", help="Read minute samples for the single registered DLC")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        audit(args.utilization)


if __name__ == "__main__":
    main()
