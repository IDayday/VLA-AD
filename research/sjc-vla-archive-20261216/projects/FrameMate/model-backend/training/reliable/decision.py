"""Apply plan 011 directly to real paired service metrics."""

import argparse
import json
from pathlib import Path


def decide(report, fixed, latency, baseline_latency, split="blind2"):
    b = report[f"{split}/B09"]
    c = report[f"{split}/B10"]
    checks = {
        "new_authors": c["photos"] == b["photos"] and c["photos"] >= 36,
        "independent_authors_by_subject": c["authors"] == c["photos"]
        and c["kinds"]["head"] == 2 * c["kinds"]["flower"] == 2 * c["kinds"]["insect"],
        "overall_70_percent": c["cut"]["rate"] >= 0.70,
        "failure_reduction_25_percent": 4 * (c["cut"]["total"] - c["cut"]["n"])
        <= 3 * (b["cut"]["total"] - b["cut"]["n"]),
        "horizontal_60_percent_and_no_regression": c["horizontal"]["rate"]
        >= max(0.60, b["horizontal"]["rate"]),
        "vertical_no_regression": c["vertical"]["rate"] >= b["vertical"]["rate"],
        "two_abstentions_at_most_15_percent": c["refused"]["rate"] <= 0.15,
        "early_hold_at_most_10_percent": c["early_hold"]["rate"] <= 0.10,
        "intact_recut_not_higher": c["full_recut"]["n"] <= b["full_recut"]["n"],
        "intact_held_not_lower": c["full_held"]["n"] >= b["full_held"]["n"],
        "old_intact_preserved": report["b09/B10"]["full_recut"]
        == dict(n=0, total=36, rate=0),
        "jitter_80_percent": c["jitter"]["total"] == c["photos"]
        and c["jitter"]["rate"] >= 0.80,
        "new_negative_cohort": all(
            c["negative"][k]["total"] >= 6
            for k in ("low_light", "no_subject", "outside")
        ),
        "new_false_accept_not_higher": c["false_accept"]["rate"]
        <= b["false_accept"]["rate"],
        "old_joint": fixed["summary"]["joint_correct"]["count"] >= 10
        and fixed["summary"]["joint_correct"]["total"] == 12,
        "old_abstentions": fixed["summary"]["correct_reason"] == dict(count=6, total=6),
        "old_edge_cases": {
            r["id"] for r in fixed["rows"] if r.get("extend") and r["joint_correct"]
        }
        == {"portrait-kerwin", "macro-moth"},
        "service_budget": all(r["max_ms"] < 2500 for r in report.values())
        and fixed["summary"]["invalid_exchanges"] == 0
        and all(r["elapsed_ms"] < 2500 for r in fixed["rows"]),
        "steady_latency": all(
            run["steady"][k]["n"] == 8 and run["steady"][k]["p95_ms"] <= 150
            for run in (latency, baseline_latency)
            for k in ("4:3", "3:4", "1:1")
        ),
    }
    return {"accepted": all(checks.values()), "checks": checks}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("report", "fixed", "latency", "baseline-latency"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--split", choices=("blind", "blind2"), default="blind2")
    a = cli.parse_args()
    result = decide(
        *(
            json.loads(p.read_bytes())
            for p in (a.report, a.fixed, a.latency, a.baseline_latency)
        ),
        split=a.split,
    )
    print(json.dumps(result, indent=2))
