"""Use the public utilization collector with a project-local view of this batch's nodes."""

import argparse
import fcntl
import json
import sys
from pathlib import Path
from time import sleep
from types import SimpleNamespace

from probe_dlc import PROJECT, TASK


BASELINE_JOBS = ("dlcdaki6jfuswd6g", "dlci0dlorkwoa2lb", "dlc1iwvll78s9wt9", "dlc1nwoah7b1s7wf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--attachment", type=Path, help="Collect for a verified replacement roster")
    args = parser.parse_args()
    facility = PROJECT.parent / "compute-pool"
    sys.path.insert(0, str(facility))
    from poollib.common import atomic, read, stamp
    from poollib.lifetime import collect_once

    shared = facility / "pools/main"
    cache = TASK / "work/utilization"
    jobs = BASELINE_JOBS
    if args.attachment:
        attachment = args.attachment.resolve(strict=True)
        if not attachment.is_relative_to(TASK / "work"):
            parser.error("Use an attachment receipt from this campaign")
        jobs = tuple(read(attachment)["nodes"])
        cache = attachment.parent / "utilization"
    (cache / "bindings").mkdir(parents=True, exist_ok=True)
    pool = SimpleNamespace(path=cache, shared_id=read(shared / "POOL.json")["shared_id"])
    with (cache / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for job in jobs:
                for binding_path in (shared / "bindings").glob(f"{job}-*.json"):
                    binding = read(binding_path)
                    if binding["instance_id"] != job:
                        raise ValueError(f"Unexpected binding identity for {job}")
                    node = binding["node"]
                    stored_node = cache / "nodes" / node
                    stored_node.mkdir(parents=True, exist_ok=True)
                    atomic(stored_node / "HELLO.json", read(shared / "nodes" / node / "HELLO.json"))
                    atomic(cache / "bindings" / binding_path.name, binding)
            rows = collect_once(pool)
            print(json.dumps({"utc": stamp(), "jobs": rows}), flush=True)
            if args.once:
                return
            sleep(60)


if __name__ == "__main__":
    main()
