"""Admit the next ranked scheme after the current full evaluation is accepted."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from full_eval import rank_root
from full_prepare import ROOT
from full_summary import rollup
from prepare import PROJECT, TASK, read, write
from batch_contract import exclusive

POOL = PROJECT.parent/"compute-pool"
QUEUE = POOL/"pools/main"
GROUP = "qwen1129-b4-full"
SOURCES = ("full_eval","full_prepare","full_summary","prepare","infer_stable","score_campaign","cpfs_claims","pipeline")


def utc():
    return datetime.now(timezone.utc)


def emit(**fields):
    print(json.dumps({"utc":utc().isoformat(),**fields},ensure_ascii=False),flush=True)


def submit(rank,side):
    retry = rank_root(rank)/f"retry-{side}.json"
    ident=read(retry)["id"] if retry.exists() else f"{GROUP}-r{rank:02d}-{side}"
    task=QUEUE/"tasks"/f"{ident}.json"
    if not task.exists():
        args=[str(POOL/"bin/pool"),"submit","--id",ident,"--group",GROUP,"--gpus","16","--cpus","144",
              "--mem-gb","260","--priority",str(10 if side=="a" else 11),"--label","mode=production",
              "--cwd",str(TASK)]
        for prereq in (ROOT/"inputs.json",ROOT/"smoke.json",rank_root(rank)/"request.json"):
            args.extend(["--require-status",f"{prereq}=accepted"])
        for source in SOURCES:
            args.extend(["--code",str(TASK/"code"/(source+".py"))])
        for kv in ("OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1","OMP_NUM_THREADS=1",
                   f"QWEN_DRIVE_RUN_CACHE={ROOT/'runtime'}"):
            args.extend(["--env",kv])
        args.extend(["--",str(PROJECT/"1125-qwen_drive_integration/code/run_model.sh"),
                     str(TASK/"code/full_eval.py"),"launch",str(rank)])
        result=subprocess.run(args,check=True,capture_output=True,text=True)
        write(rank_root(rank)/f"queue-{side}.json",json.loads(result.stdout))
    return ident


def await_rank(rank, jobs):
    root = rank_root(rank)
    while True:
        if (root/"acceptance.json").exists():
            result = read(root/"acceptance.json")
            assert result["status"]=="accepted" and result["rank"]==rank
            assert {k:v["scenes"] for k,v in result["splits"].items()}=={"TEST":12146,"TRAIN":85813}
            emit(event="accepted",rank=rank,scheme=result["scheme"],splits=result["splits"])
            return True
        if (root/"deadline-closed.json").exists():
            emit(event="deadline_before_start",rank=rank)
            return False
        progress = {}
        for path in root.glob("live-*.json"):
            try:
                progress[path.stem.removeprefix("live-")] = read(path)
            except OSError:
                continue
        states = {}
        for job in jobs:
            result=QUEUE/"results"/f"{job}.json"
            invalid=QUEUE/"invalid"/f"{job}.json"
            owner=QUEUE/"claims"/job/"OWNER.json"
            file=next((p for p in (result,invalid,owner) if p.exists()),None)
            if file:
                states[job]=read(file)
        bad={k:v for k,v in states.items() if v.get("status") in ("INVALID","FAILED","LOST")}
        emit(event="attention" if bad else "running",rank=rank,progress=progress,
             states={k:(v.get("status"),v.get("node")) for k,v in states.items()},bad=bad)
        if bad:
            raise RuntimeError(f"Evaluation {rank} needs recovery: {bad}")
        time.sleep(30)


def main():
    with exclusive(ROOT/"supervisor.lock"):
        while not all((ROOT/name).exists() for name in ("schedule.json","inputs.json","smoke.json")):
            emit(event="preparing")
            time.sleep(10)
        schedule = read(ROOT/"schedule.json")
        assert schedule["status"] == read(ROOT/"inputs.json")["status"] == read(ROOT/"smoke.json")["status"] == "accepted"
        cutoff = datetime.fromisoformat(schedule["cutoff_utc"])
        for rank,scheme in enumerate(schedule["schemes"],1):
            root=rank_root(rank)
            if (root/"acceptance.json").exists():
                continue
            request=root/"request.json"
            if not request.exists():
                now=utc()
                if now>=cutoff:
                    break
                write(request,{"status":"accepted","rank":rank,"scheme":scheme,"requested_utc":now.isoformat()})
            jobs=[submit(rank,side) for side in ("a","b")]
            if not await_rank(rank,jobs):
                break
            rollup("running")
        result=rollup("accepted")
        emit(event="complete",count=result["schemes_completed"],trajectories=result["trajectories"])


if __name__ == "__main__":
    main()
