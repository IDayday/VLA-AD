"""Record completed V-8 rollouts excluded by the NavSafe scorer."""

import argparse
import json
import re
from pathlib import Path

from navsafe.benchmark.scenario_rules import rules_for_scenario
from navsafe.benchmark.scoring.from_run import scenario_meta_for


ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/mnt/data/NavSafe/full_test")
POOL = ROOT.parents[2] / "compute-pool/pools/main"
SEED = 20261121
NO_EVENT = re.compile(r"\[navsafe-eval\] WARNING: navsafe scoring failed, no navsafe_metrics\.json written: "
                      r"ValueError: ego never entered the intersection in (\d+) scored frames \(ended ([a-z_]+)\) "
                      r"— the event was never met, so not entering the turn lane is not evidence of compliance")


def read(path):
    return json.loads(path.read_text())


def exclusion(case, variant):
    if (case / "accepted.json").is_file() or (case / "navsafe_metrics.json").is_file():
        return None
    failures = sorted(case.glob("failure-*.json"))
    if not failures or read(failures[-1])["detail"] != f"NavSafe returned 0 without metrics for {case.name}":
        return None
    log = case / "eval.log"
    matches = NO_EVENT.findall(log.read_text())
    if not matches:
        return None
    frames, termination = matches[-1]
    raw_metrics = case / "metrics.json"
    metrics = read(raw_metrics)
    plans = read(case / "plan_records.json")
    rules = rules_for_scenario(scenario_meta_for(DATA / case.name / "arrow"))
    if (rules.hold_region != "no_turn_lane" or metrics["termination_reason"] != termination
            or len(plans["executed"]) != metrics["total_frames"]
            or metrics["total_frames"] - plans["handoff_frame"] != int(frames)
            or not any(not step.get("is_warmup", False) for step in plans["predictions"])):
        return None
    coc = None
    if variant == "coc":
        rows = [json.loads(line) for line in (case / "coc.jsonl").read_text().splitlines()]
        if not rows or any(row["token"] != case.name for row in rows):
            return None
        coc = dict(steps=len(rows), nonempty=sum(bool(row["text"]) for row in rows),
                   at_budget=sum(row["boundary_at_budget"] for row in rows))
    return dict(status="unscorable", token=case.name, variant=variant, seed=SEED, driving_score=None, success=None,
                termination=termination, frames=metrics["total_frames"], insert_dims_offset="0,0,0", coc=coc,
                metrics=str(raw_metrics), scoring_log=str(log), exclusion="V-8 intersection event not reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("plain", "coc"))
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    root = ROOT / "runs/navsafe" / args.variant / str(SEED)
    task = f"edge1210-frozen-e04-navsafe-{args.variant}-s{SEED}"
    if args.record and read(POOL / "results" / f"{task}.json")["status"] != "FAILED":
        raise RuntimeError("Exclusions may be recorded only after the original worker has exited with failures")
    cases = sorted({file.parent for file in root.glob("*/failure-*.json")})
    for case in cases:
        row = exclusion(case, args.variant)
        if row is None:
            continue
        if args.record:
            temp = case / "accepted.tmp"
            temp.write_text(json.dumps(row, indent=2) + "\n")
            temp.replace(case / "accepted.json")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
