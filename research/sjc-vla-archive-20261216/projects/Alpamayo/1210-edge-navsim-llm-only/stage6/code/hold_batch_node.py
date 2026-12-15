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
        if (reservation["after_epoch"] != args.after_epoch or
                reservation["status"] == "RELEASED"):
            write(log, dict(status="RELEASED", after_epoch=args.after_epoch,
                            job=args.job, time=time.time()))
            print(json.dumps(dict(status="RELEASED", job=args.job)), flush=True)
            return
        assert reservation["status"] in ("PREPARED", "SCORING")
        write(log, dict(status="WAITING_FOR_BATCH_DECISION", after_epoch=args.after_epoch,
                        job=args.job, time=time.time(), scientific_task=False,
                        gpu_allocation=False, idle_fill_allowed=True))
        run_dir = os.environ.get("COMPUTE_POOL_RUN_DIR")
        if run_dir:
            write(Path(run_dir) / "PROGRESS.json",
                  dict(time=time.time(), phase="waiting-for-batch-decision", completed=0, total=1))
        time.sleep(2)


if __name__ == "__main__":
    main()
