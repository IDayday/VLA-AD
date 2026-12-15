"""Reserve ordinary CPU capacity while the public worker fills otherwise idle GPUs."""
import argparse
import json
import os
import time
from pathlib import Path

from source_data import ROOT, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("after_epoch", type=int)
    parser.add_argument("job")
    args = parser.parse_args()
    path = ROOT / "records/current-batch-handoff.json"
    log = ROOT / "records/node-holds" / f"e{args.after_epoch:02}-{args.job}.json"
    while True:
        reservation = read(path)
        assert args.job in reservation["training_jobs"]
        decision = read(ROOT / "records/adaptive-decision.json")
        ready = False
        if decision.get("through_epoch", 0) >= args.after_epoch:
            batch = decision.get("next_batch", {})
            if decision["status"] == "CONTINUE" and batch.get("status") == "SUBMITTED":
                ready = read(Path(batch["attempt"]) / "start.json")["status"] == "PASS"
            elif decision["status"] == "STOP":
                queue = ROOT / "records/adaptive-navhard-queue.json"
                ready = queue.exists() and read(queue)["status"] == "SUBMITTED"
        if reservation["after_epoch"] != args.after_epoch or ready:
            write(log, dict(status="RELEASED", after_epoch=args.after_epoch,
                            job=args.job, time=time.time()))
            print(json.dumps(dict(status="RELEASED", job=args.job)), flush=True)
            return
        write(log, dict(status="WAITING_FOR_BATCH_DECISION", after_epoch=args.after_epoch,
                        job=args.job, time=time.time(), scientific_task=False,
                        gpu_allocation=False, idle_fill_allowed=True))
        time.sleep(2)


if __name__ == "__main__":
    main()
