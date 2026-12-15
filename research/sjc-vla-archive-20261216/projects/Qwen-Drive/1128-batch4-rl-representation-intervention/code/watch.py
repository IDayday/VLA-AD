"""Wait for the two scientific receipts using the public pool's task records."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from prepare import PROJECT, WORK, read

POOL = PROJECT.parent / "compute-pool/pools/main"
GROUP = "qwen1128-b4-p1"
PHASES = {"main": 469350, "recheck": 14624}


def peek(path):
    for attempt in range(3):
        try:
            return read(path)
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError):
            if attempt == 2:
                raise
            time.sleep(.15)


def inspect(phase):
    root = WORK / phase
    receipt = peek(root / "acceptance.json")
    accepted = bool(receipt and receipt.get("status") == "accepted"
                    and receipt.get("trajectories") == PHASES[phase])
    counters = [peek(p) for p in root.glob("live-*.json")]
    live = [c for c in counters if c is not None]
    return {"accepted": accepted, "scored": max((v["scored"] for v in live), default=0),
            "generated": max((v["generated"] for v in live), default=0),
            "total": PHASES[phase], "live": live}


def tasks():
    found = {}
    for task in sorted((POOL / "tasks").glob(GROUP + "-*.json")):
        claim = POOL / "claims" / task.stem
        result = peek(POOL / "results" / task.name) or peek(POOL / "invalid" / task.name)
        owner = peek(claim / "OWNER.json")
        progress = peek(claim / "PROGRESS.json")
        if result:
            found[task.stem] = {"status": result["status"], "node": result.get("node"),
                               "time": result.get("time"), "returncode": result.get("returncode")}
        elif owner:
            node = owner["node"]
            live = peek(POOL / "nodes" / node / "LIVE.json")
            found[task.stem] = {"status":"RUNNING" if progress else "CLAIMED", "node":node,
                               "progress":progress,"heartbeat":live.get("time") if live else None}
        else:
            found[task.stem] = {"status":"WAITING"}
    return found


def main():
    superseded = set(sys.argv[1:])
    while True:
        phases = {p: inspect(p) for p in PHASES}
        queue = tasks()
        pending = peek(WORK / "node-wait/RESULT.json") or peek(WORK / "node-wait/STATE.json")
        admitted = peek(WORK / "node-added.json")
        pending = {k:pending[k] for k in ("checked_at_utc","jobs") if k in pending} if pending else {}
        completed = all(p["accepted"] for p in phases.values())
        warning = {k:v for k,v in queue.items()
                   if k not in superseded and v["status"] in ("FAILED","INVALID","LOST")}
        now = datetime.now(timezone.utc)
        for k, task in queue.items():
            if task.get("heartbeat") and (now-datetime.fromisoformat(task["heartbeat"])).total_seconds()>240:
                warning[k] = task | {"issue":"worker heartbeat older than four minutes"}
            p = task.get("progress")
            if p and (now-datetime.fromisoformat(p["advanced_at"])).total_seconds()>900:
                warning[k] = task | {"issue":"official score count unchanged for fifteen minutes"}
        data = {"event":"accepted" if completed else "attention" if warning else "running",
                "utc":now.isoformat(),"phases":phases,"tasks":queue,"node_wait":pending,"node_added":admitted,
                "attention":warning}
        print(json.dumps(data,separators=(",",":")),flush=True)
        if completed:
            return 0
        if warning:
            return 2
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
