"""Apply the pre-registered B09 promotion gates to both paired splits and old v1 cases."""

import argparse
import json
from pathlib import Path


def decide(report, fixed, candidate):
    checks = {}
    for split in ("dev", "blind"):
        base = report[f"{split}/B04/follow"]
        new = report[f"{split}/{candidate}/follow"]
        stationary = report[f"{split}/B04/stay"]

        def fraction(group, key):
            return group[key] / group["n"]

        gain = fraction(new["cut"], "success") - max(
            fraction(x["cut"], "success") for x in (base, stationary)
        )
        checks[split + "_gain_over_both_at_least_10pp"] = gain >= 0.10 - 1e-9
        checks[split + "_complete_start_recut_not_higher"] = fraction(
            new["full"], "recut"
        ) <= fraction(base["full"], "recut")

        def coverage(scores):
            return sum(r["visible_start"] for r in scores.values()) / sum(
                r["n"] for r in scores.values()
            )

        checks[split + "_first_frame_coverage"] = (
            coverage(new) >= coverage(base) - 0.02 - 1e-9
        )
        checks[split + "_deadline"] = all(r["max_ms"] < 2500 for r in new.values())
    blind = report[f"blind/{candidate}/follow"]["cut"]
    checks["blind_at_least_half_completed_and_held"] = (
        blind["success"] * 2 >= blind["n"]
    )
    summary = fixed["summary"]
    checks["free_view_joint"] = (
        summary["joint_correct"]["total"] == 12
        and summary["joint_correct"]["count"] >= 9
    )
    checks["rejects"] = summary["false_accept"] == dict(count=0, total=6)
    clipped = [r for r in fixed["rows"] if r.get("extend")]
    checks["two_edge_cases"] = len(clipped) == 2 and all(
        r["joint_correct"] for r in clipped
    )
    checks["old_contract"] = summary["invalid_exchanges"] == 0 and all(
        r["elapsed_ms"] < 2500 for r in fixed["rows"]
    )
    return dict(accepted=all(checks.values()), checks=checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--fixed", type=Path, required=True)
    cli.add_argument("--candidate", required=True)
    a = cli.parse_args()
    print(
        json.dumps(
            decide(
                json.loads(a.report.read_text()),
                json.loads(a.fixed.read_text()),
                a.candidate,
            ),
            indent=2,
        )
    )
