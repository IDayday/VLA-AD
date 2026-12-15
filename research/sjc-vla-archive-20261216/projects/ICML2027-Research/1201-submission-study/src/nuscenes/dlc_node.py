"""Handle one authorized 16-device allocation; no cloud or pool operations here."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from data import INPUT, OUTPUT, PACKAGE, read, sha


sys.path.insert(0,str(PACKAGE/"src"))
from dlc_scope import require


def launch(stage):
    job,host=require()
    ids=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(ids)!=16 or len(set(ids))!=16 or not all(ids):
        raise ValueError("Expected 16 distinct assigned accelerators")
    folder=OUTPUT/"dlc-logs"/(stage+"-"+job)
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[]
    try:
        for rank,device in enumerate(ids):
            invocation=(["smoke-rank",str(rank)] if stage=="smoke" else
                        ["infer","--split","confirmation","--rank",str(rank),"--world-size","16"])
            with (folder/f"rank-{rank:02d}.log").open("ab") as log:
                jobs.append(subprocess.Popen(["bash",str(Path(__file__).with_name("run_model.sh")),*invocation],
                    cwd=PACKAGE,env={**os.environ,"CUDA_VISIBLE_DEVICES":device},stdout=log,stderr=log))
        codes=[proc.wait() for proc in jobs]
    except BaseException:
        for proc in jobs:
            if proc.poll() is None: proc.terminate()
        for proc in jobs: proc.wait()
        raise
    if any(codes):
        raise RuntimeError(f"Rank exits {codes}")
    if stage=="smoke":
        receipts=[OUTPUT/"dlc-smoke"/job/f"device-{r:02d}"/"parity.json" for r in range(16)]
        if not all(p.exists() for p in receipts):
            raise RuntimeError("Missing replica")
        max_distance=max(max(read(p)["max_xy_m_to_dsw_by_branch"].values()) for p in receipts)
        parity={"max_xy_m_to_dsw":max_distance}
    else:
        receipts=[OUTPUT/"confirmation-infer"/f"rank-{r}.json" for r in range(16)]
        rows=[row for p in receipts for row in read(p)["cases"]]
        target=read(INPUT/"confirmation-visual.json")["cases"]
        if len(rows)!=24 or len({r["token"] for r in rows})!=24:
            raise RuntimeError("Duplicate/incorrect token count")
        assert len(rows)==24 and {r["token"] for r in rows}=={c["token"] for c in target}
        assert all(sha(OUTPUT/"confirmation-infer"/(r["token"]+".json"))==r["sha256"] for r in rows)
        parity={}
    import json
    (folder/"accepted.json").write_text(json.dumps(dict(job=job,host=host,stage=stage,ranks=16,
        devices=ids,receipts={str(p.relative_to(PACKAGE)):sha(p) for p in receipts},**parity),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("smoke","confirm"))
    launch(p.parse_args().stage)
