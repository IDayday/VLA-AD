"""Run one independent HUGSIM/Qwen process per assigned accelerator and verify shard coverage."""
import argparse
import os
from pathlib import Path
import subprocess
from time import monotonic
from dlc_scope import require
from hug_board import DIRECTORY,select
from study_common import TASK,digest,load,save


def main(stage,split):
    job,host=require()
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(devices)!=16 or len(set(devices))!=16 or "" in devices:
        raise ValueError(f"Expected a real 16-device allocation, got {len(devices)}")
    batch=f"{stage}-{split}-{job}"
    folder=TASK/"logs"/"dlc-hug"/batch
    folder.mkdir(parents=True,exist_ok=True)
    workers=[]
    tick=monotonic()
    try:
        for rank,device in enumerate(devices):
            common=["--split",split,"--rank",str(rank),"--shards","16"]
            if stage=="accept":
                command=["verify","--rank",str(rank),"--run",batch]
            elif stage=="native_accept":
                command=["native_verify","--rank",str(rank),"--run",batch]
            elif stage=="generate":
                command=["decode","generate",*common]
            elif stage=="prepare":
                command=["decode","prepare",*common]
            elif stage=="table":
                command=["engine","run",*common]
            else:
                command=["choice","actual",*common]
            log=(folder/f"rank-{rank:02}.log").open("ab")
            try:
                proc=subprocess.Popen(["bash",str(TASK/"src/hug_run.sh"),*command],cwd=TASK,
                      env={**os.environ,"CUDA_VISIBLE_DEVICES":device},stdout=log,stderr=subprocess.STDOUT)
            finally:
                log.close()
            workers.append(proc)
        codes=[x.wait() for x in workers]
        if any(codes):raise RuntimeError(f"HUG ranks returned {codes}. See {folder}")
    except BaseException:
        for proc in workers:
            if proc.poll() is None:proc.terminate()
        for proc in workers:proc.wait()
        raise
    rows=select(split)
    if stage in ("accept","native_accept"):
        paths=[TASK/"tmp/hug-accept"/batch/f"rank-{rank:02}.json" for rank in range(16)]
    elif stage=="generate":
        paths=[DIRECTORY/"candidates"/(r["id"]+".json") for r in rows]
    elif stage=="prepare":
        paths=[DIRECTORY/"controls"/(r["id"]+".json") for r in rows]
    elif stage=="table":
        paths=[TASK/"results/hug"/split/(r["id"]+".json") for r in rows]
    else:
        ids=set(load(DIRECTORY/"choice-lock.json")["actual_case_ids"])
        paths=[TASK/"results/hug-choice/actual"/split/(r["id"]+".json") for r in rows if r["id"] in ids]
    doc={str(p.relative_to(TASK)):digest(p) for p in paths}
    save(folder/"accepted.json",{"status":"complete","stage":stage,"split":split,"job":job,"hostname":host,
         "devices":devices,"elapsed_s":monotonic()-tick,"outputs":doc})
    print(stage,split,len(doc),"covered",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("accept","native_accept","generate","prepare","table","choice"))
    p.add_argument("split",choices=("development","confirmation"))
    args=p.parse_args()
    main(args.stage,args.split)
