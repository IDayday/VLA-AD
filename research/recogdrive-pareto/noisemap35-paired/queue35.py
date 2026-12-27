"""One process per independently allocated device, plus CPU roles.
Use a shared private output root with working POSIX locks. No metric decisions.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SHARDS = 2


def tasks(role, workers):
    def hold(panel, arm, e):
        return (f"{panel}-{arm}-{e:02}", ["counts35.py", "held", "--panel", panel,
                 "--arm", arm, "--epoch", str(e), "--workers", str(workers)], [])
    if role == "cpu":
        yield "panel", ["panel35.py"], []
        for panel in ("dev","extra"):
            yield "switch-"+panel, ["switch35.py","--panel",panel], []
        for panel in ("dev","extra"):
            for a,e in [("D0",0), ("E",20), ("F",20)]:
                yield hold(panel,a,e)
        for a in ("E","F"):
            yield hold("dev",a,15)
        for a in ("G1","G2"):
            for e in (5,10):
                yield hold("dev",a,e)
    elif role == "late":
        for a in ("G1","G2"):
            for p,e in (("dev",15),("dev",20),("extra",20)):
                yield hold(p,a,e)
        for panel in ("dev","extra"):
            yield "switch-g-"+panel, ["switch35.py","--panel",panel,"--with-g"], []
    else:
        # GPU workers can launch the same CPU panel if the CPU slot is busy.
        yield "panel", ["panel35.py"], []
        for shard in range(SHARDS):
            for a in ("D0","E"):
                yield f"factor-{a}-{shard}", ["runner35.py","--arm",a,"--shards",str(SHARDS),
                     "--shard",str(shard),"--workers",str(workers)], ["panel"]
        for a in ("D0","E"):
            yield "counts-"+a, ["counts35.py","paired","--arm",a], [
                     f"factor-{a}-{j}" for j in range(SHARDS)]
        for e in (5,10):
            yield hold("dev","E",e)
        for p in ("dev","extra"):
            for a in ("A","B"):
                yield hold(p,a,20)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=["cpu","device","late"])
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.workers<1:
        parser.error("workers must be positive")
    root=Path(os.environ["OUT35"])
    locks=root/"private/locks"
    status=root/"public/jobs"
    locks.mkdir(parents=True,exist_ok=True)
    status.mkdir(parents=True,exist_ok=True)
    jobs=list(tasks(args.role,args.workers))
    def done(k):
        return (status/(k+".json")).exists()
    failed=set()
    while True:
        progressed=False
        for name,cmd,deps in jobs:
            if args.role=="device" and (root/"YIELD").exists():
                return 75
            if done(name) or name in failed or not all(map(done,deps)):
                continue
            with (locks/name).open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if done(name):
                    continue
                print("RUN",name,flush=True)
                ret=subprocess.run([sys.executable,"-Bu",*cmd],cwd=Path(__file__).resolve().parent).returncode
                if ret==0:
                    q=status/(name+".json")
                    tmp=q.with_suffix(".writing")
                    tmp.write_text(json.dumps(dict(job=name,completed=True))+"\n")
                    tmp.replace(q)
                    progressed=True
                elif ret==75:
                    print("PENDING",name,flush=True)
                else:
                    print("TECHNICAL",name,ret,flush=True)
                    failed.add(name)
        pending=[n for n,_,_ in jobs if not done(n)]
        if not pending:
            return 0
        if progressed:
            continue
        print("PENDING",pending,"FAILURES",sorted(failed),flush=True)
        if failed:
            return 1
        if not args.follow:
            return 75
        time.sleep(90 if args.role=="late" else 15)


if __name__=="__main__":
    raise SystemExit(main())
