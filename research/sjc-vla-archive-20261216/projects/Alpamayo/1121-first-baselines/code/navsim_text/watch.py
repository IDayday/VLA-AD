"""Monitor just the two reserved nodes and this replay's public pool records."""

from datetime import datetime, timezone
from time import sleep

from text_paths import PROJECT, WORK, read


POOL = PROJECT.parent / "compute-pool/pools/main"


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return {}


def age(stamp):
    return (datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds()


def snapshot(jobs):
    lines = []
    for item in jobs:
        task = item["id"]
        node = item["job_id"] + "-master-0"
        folder = POOL / "claims" / task
        result = optional(POOL / "results" / f"{task}.json")
        if result:
            if result["status"] == "COMPLETE" and result["node"] == node:
                lines.append(f"{task} COMPLETE {item['cases']}/{item['cases']}")
                continue
            raise RuntimeError(f"{task} {result['status']} on {result.get('node')}")
        if (POOL / "invalid" / f"{task}.json").exists():
            raise RuntimeError(f"{task} is invalid")
        live = read(POOL / "nodes" / node / "LIVE.json")
        if age(live["time"]) > 240:
            raise RuntimeError(f"{node} worker heartbeat is older than 4 minutes")
        started = optional(folder / "STARTED.json")
        owner = optional(folder / "OWNER.json")
        if owner and owner["node"] != node:
            raise RuntimeError(f"{task} claimed on {owner['node']}")
        progress = optional(folder / "PROGRESS.json")
        if started and age(progress.get("advanced_at", started["time"])) > 1800:
            raise RuntimeError(f"{task} has made no progress for 30 minutes")
        state = "RUNNING" if started else ("CLAIMED" if owner else "QUEUED")
        lines.append(f"{task} {state} {progress.get('completed', 0)}/{item['cases']}")
    return lines


def main():
    submission = read(WORK / "submission.json")
    jobs = submission["gates"] + submission["formal"]
    previous = None
    while True:
        lines = snapshot(jobs)
        if lines != previous:
            print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *lines, sep="\n", flush=True)
            previous = lines
        if all(" COMPLETE " in line for line in lines):
            return
        sleep(30)


if __name__ == "__main__":
    main()
