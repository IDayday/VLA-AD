"""Companion to the workspace watcher for the requested inclusive remaining quota."""
import asyncio
import argparse
import json
import os
import fcntl
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, "/mnt/workspace/codex-quota-monitor")
from watch import query

DEST = Path(__file__).resolve().parents[1] / "evidence/resume-1204"


def stock_process(pid,threshold):
    try:
        proc=Path("/proc")/str(pid)
        args=proc.joinpath("cmdline").read_bytes().split(b"\0")
        return (b"/mnt/workspace/codex-quota-monitor/watch.py" in args and
                args[args.index(b"--threshold")+1]==str(threshold).encode() and proc.joinpath("cwd").resolve()==DEST.parents[2])
    except (OSError,ValueError,IndexError):
        return False


async def main(threshold,existing_pid=None):
    lock=(DEST/"quota-guard.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stock=existing_pid
    logfile=(DEST/"quota-watch.jsonl").open("a",buffering=1)
    child=None
    socket = Path(os.environ["CODEX_HOME"]) / "app-server-control/app-server-control.sock"
    while True:
        if child is not None:child.poll()
        try:
            sample = await asyncio.wait_for(query(socket), timeout=20)
        except Exception as exc:
            print(type(exc).__name__, flush=True)
        else:
            now = datetime.now(timezone.utc)
            reading = {"reported_at_beijing": now.astimezone(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                       "remaining_percent": sample.remaining, "threshold_percent": threshold,
                       "next_reset_utc": sample.resets_at_utc}
            tmp = DEST / ".quota-latest.tmp"
            tmp.write_text(json.dumps(reading) + "\n")
            tmp.replace(DEST / "quota-latest.json")
            if sample.remaining <= threshold:
                tmp=DEST/".quota-at-boundary.tmp"
                tmp.write_text(json.dumps(reading)+"\n")
                tmp.replace(DEST/"quota-at-boundary.json")
                print(json.dumps(reading), flush=True)
                return
        if existing_pid is not None and not stock_process(stock,threshold):
            child=subprocess.Popen([sys.executable,"-uB","/mnt/workspace/codex-quota-monitor/watch.py","--threshold",str(threshold)],
                                   cwd=DEST.parents[2],stdout=logfile,stderr=logfile,start_new_session=True)
            print("Restarted the workspace watcher",threshold,stock,child.pid,flush=True)
            stock=child.pid
        if existing_pid is not None:
            state={"guard_pid":os.getpid(),"workspace_watcher_pid":stock,"threshold":threshold,
                   "updated_utc":datetime.now(timezone.utc).isoformat()}
            (DEST/"quota-processes.json").write_text(json.dumps(state)+"\n")
        await asyncio.sleep(60)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold",required=True,type=int,choices=range(101),metavar="PERCENT")
    parser.add_argument("existing_pid",nargs="?",type=int)
    args=parser.parse_args()
    asyncio.run(main(args.threshold,args.existing_pid))
