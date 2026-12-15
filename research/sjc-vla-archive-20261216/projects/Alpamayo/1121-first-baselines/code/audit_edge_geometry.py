"""Verify that the Edge geometry retry replaces only failed formal cases."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from campaign import SEEDS, TASK, inventories, write_json


FALLBACK = re.compile(r"EDGE_GEOMETRY_NAV_FALLBACK ([0-9a-f-]+) (\d+)")


def receipts(batch, retry):
    plan = json.loads((batch / "plan.json").read_text())
    if (plan["model"], plan["navigation"], plan.get("edge_empty_geometry_nav", False)) != (
        "edge", "geometry", retry
    ):
        raise ValueError(f"Unexpected navigation policy in {batch}")
    staged = {(case["clip_id"], case["seed"]) for case in plan["cases"]}
    rows = {}
    for path in (batch / "output").glob("rank-*/receipts/*.json"):
        row = json.loads(path.read_text())
        key = row["clip_id"], row["seed"]
        if key in rows or (row["model"], row["navigation"]) != ("edge", "geometry"):
            raise ValueError(f"Invalid or duplicate receipt {path}")
        rows[key] = row
    if rows.keys() != staged:
        raise ValueError(f"Incomplete receipts in {batch}")
    return rows


def fallback_steps(logs, sessions):
    steps = defaultdict(set)
    for path in logs:
        with path.open() as reader:
            for line in reader:
                match = FALLBACK.search(line)
                if match:
                    session, timestamp = match.group(1), int(match.group(2))
                    if session not in sessions or timestamp in steps[session]:
                        raise ValueError(f"Unexpected session or duplicate event in {path}: {match.group(0)}")
                    steps[session].add(timestamp)
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("repair", type=Path)
    args = parser.parse_args()
    work = TASK / "work"
    original = receipts(args.original, retry=False)
    repaired = receipts(args.repair, retry=True)
    full, filtered = inventories()
    expected = {(clip, seed) for clip in full.keys() - filtered.keys() for seed in SEEDS}
    failed = {key for key, row in original.items() if not row["success"]}
    if original.keys() != expected or repaired.keys() != failed or not all(row["success"] for row in repaired.values()):
        raise ValueError("The original panel and successful repair receipts do not cover exactly the required cases")

    dsw_acceptance_path = work / "acceptance/dsw-edge-geometry-fallback-v1/acceptance.json"
    dsw = json.loads(dsw_acceptance_path.read_text())
    (smoke,) = dsw["rollouts"]
    smoke_key = smoke["clip_id"], smoke["seed"]
    if (dsw["status"] != "accepted" or not smoke["success"] or smoke_key not in failed
            or (smoke["model"], smoke["navigation"]) != ("edge", "geometry")):
        raise ValueError("The smoke test did not reproduce an original failed case")
    smoke_logs = (work / "dsw-edge-geometry-fallback-v1").glob("rank-*/driver.log")
    smoke_steps = fallback_steps(smoke_logs, {smoke["rollout_uuid"]})[smoke["rollout_uuid"]]
    if not smoke_steps:
        raise ValueError("The smoke rollout did not exercise the navigation fallback")

    steps = fallback_steps((args.repair / "output").glob("rank-*/driver.log"),
                           {row["rollout_uuid"] for row in repaired.values()})
    if not steps:
        raise ValueError("The formal retry did not record any fallback step")
    errors = Counter(original[key]["error"] for key in failed)
    evidence = {
        "original_task": args.original.name,
        "repair_task": args.repair.name,
        "original_successes_retained": len(expected - failed),
        "original_failure_reasons": dict(errors),
        "repair_successes": len(repaired),
        "repair_rollouts_with_fallback": len(steps),
        "repair_fallback_steps": sum(map(len, steps.values())),
        "dsw_acceptance": str(dsw_acceptance_path),
        "dsw_fallback_steps": len(smoke_steps),
        "repaired_cases": [
            {"clip_id": clip, "seed": seed, "rollout_uuid": row["rollout_uuid"],
             "fallback_timestamps_us": sorted(steps.get(row["rollout_uuid"], ()))}
            for (clip, seed), row in sorted(repaired.items())
        ],
    }
    output = work / "acceptance/edge-geometry-remediation.json"
    write_json(output, evidence)
    print(output)


if __name__ == "__main__":
    main()
