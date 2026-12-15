"""Foreground wait for stage one's requested epoch-boundary handoff."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from pause_at_checkpoint import CLAIM, EPOCH_STEPS, NODE, TASK, TASK_ID, checkpoint


RECORDS = TASK / "records"
POOL = CLAIM.parents[1]
JOB = NODE.removesuffix("-master-0")
PYTHON = TASK.parent / "1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epoch", type=int)
    epoch = parser.parse_args().epoch
    saved = None
    path = POOL / "results" / f"{TASK_ID}.json"
    last = None
    while saved is None:
        if path.is_file():
            raise RuntimeError("Stage one terminated before the requested pause was verified")
        try:
            candidate = checkpoint(epoch)
        except (OSError, json.JSONDecodeError):
            candidate = None
        if candidate:
            raw = subprocess.check_output([str(TASK.parents[1] / "bin/dlc-connect"), "exec", JOB,
                                           "-o", "json", "--pod", NODE, "--timeout", "25s", "--",
                                           "/usr/local/bin/python3", "-B", str(TASK / "code/pause_at_checkpoint.py"),
                                           "finish", str(epoch)], text=True)
            response = json.loads(raw)
            if response["Code"] != "Success" or response["RemoteExitCode"] != 0:
                raise RuntimeError(f"Checkpoint handoff requires attention: {response.get('Message')} {response.get('Stderr')}")
            state = json.loads(response["Stdout"])
            if state["status"] == "CHECKPOINT_SAVED_CAMPAIGN_PAUSED":
                saved = state
            elif state["status"] != last:
                print(json.dumps(state), flush=True)
                last = state["status"]
        if saved is None:
            time.sleep(20)

    deadline = time.monotonic() + 180
    while True:
        try:
            result = json.loads(path.read_text())
            live = json.loads((POOL / "nodes" / NODE / "LIVE.json").read_text())
            if all(task["id"] != TASK_ID for task in live["tasks"]):
                break
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("The checkpoint is saved, but the pool has not yet released the old allocation")
        time.sleep(5)
    verified = subprocess.check_output([str(PYTHON), "-B", str(TASK / "code/verify_frozen.py"),
                                        saved["checkpoint"]], text=True)
    outcome = dict(status="PAUSED", at=datetime.now(timezone.utc).isoformat(),
                   optimizer_step=epoch * EPOCH_STEPS, snapshot=saved, frozen=json.loads(verified), pool_result=result)
    file = RECORDS / "phase1-paused.json"
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(outcome, indent=2) + "\n")
    temp.replace(file)
    print(json.dumps({"status": "PAUSED", "epoch": epoch, "checkpoint": saved["checkpoint"]}), flush=True)


if __name__ == "__main__":
    main()
