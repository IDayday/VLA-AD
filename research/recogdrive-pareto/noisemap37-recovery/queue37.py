"""Named R37 jobs, shared nonblocking POSIX locks and atomic completion markers."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from panel36 import PARTS, SHARDS
from recover37 import root


def jobs(role, workers):
    for part in PARTS:
        for shard in range(SHARDS):
            for model in ("A10","A20","D0"):
                key=f"{model}-{part}-{shard}"
                cmd=[model,part,str(shard)]
                if role == "cpu":
                    yield "census-"+key, ["census37.py",*cmd], []
                else:
                    yield "sample-"+key, ["recover37.py",*cmd,str(workers)], []
                    yield "export-"+key, ["export37.py",*cmd], ["sample-"+key]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=["cpu","device"])
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    if not 1<=a.workers<=8:
        p.error("use 1 to 8 CPU children per GPU")
    locks=root()/"private/locks"
    status=root()/"public/jobs"
    for folder in (locks,status):
        folder.mkdir(parents=True,exist_ok=True)
    def done(key):
        return (status/(key+".json")).exists()
    failures=set()
    pending=False
    for name,cmd,needs in jobs(a.role,a.workers):
        if (root()/"YIELD").exists():
            return 75
        if done(name):
            continue
        if not all(done(k) for k in needs):
            continue  # A sibling owns this sample job or a dependency failed.
        with (locks/name).open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if done(name):
                continue
            start=time.monotonic()
            print("RUN",name,flush=True)
            # Keep the lock even if this launcher is preempted before its child.
            ret=subprocess.run([sys.executable,"-Bu",*cmd],pass_fds=(lock.fileno(),)).returncode
            if ret==75:
                pending=True
                continue
            if ret:
                failures.add(name)
                print("TECHNICAL",name,ret,flush=True)
                continue
            dest=status/(name+".json")
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(job=name,completed=True,
                                      seconds=round(time.monotonic()-start,3)))+"\n")
            tmp.replace(dest)
            print("DONE",name,flush=True)
    if failures:
        print("RETRY",sorted(failures),flush=True)
        return 1
    return 75 if pending else 0


if __name__=="__main__":
    sys.exit(main())
