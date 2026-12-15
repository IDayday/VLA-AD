"""Respect a task-local GPU handoff request between accepted HUGSIM arms."""

import argparse
from unittest.mock import patch

from qwen_cohort import read, write_local
import qwen_hugsim_extension as extension


REQUEST = extension.ROOT / "pause-after-arm.request.json"
RECEIPT = extension.ROOT / "paused-between-arms.json"


class HandoffRequested(Exception):
    pass


def run():
    if REQUEST.is_file():
        print(f"HUGSIM paused by {REQUEST.name}; no actor started", flush=True)
        return
    original_roll = extension.core.roll

    def guarded_roll(actor, case, arm):
        accepted = extension.ROOT / "episodes" / case["scenario_id"] / arm["arm_id"] / "ACCEPTED.json"
        if REQUEST.is_file() and not accepted.is_file():
            progress = extension.ROOT / "progress.json"
            write_local(RECEIPT, {"status": "paused_between_arms", "next_scenario": case["scenario_id"],
                      "next_arm": arm["arm_id"], "matched_progress": read(progress) if progress.is_file() else None,
                      "request": read(REQUEST)})
            raise HandoffRequested
        return original_roll(actor, case, arm)

    with patch.object(extension.core, "roll", guarded_roll):
        try:
            extension.run()
        except HandoffRequested:
            print("HUGSIM paused at an arm boundary; actor closed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-after-dsw-window", action="store_true", required=True)
    parser.parse_args()
    run()
