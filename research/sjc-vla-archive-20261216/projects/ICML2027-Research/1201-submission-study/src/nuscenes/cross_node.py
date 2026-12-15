"""Generate only the two extra HUG-family actions on one admitted 16-card job."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import PACKAGE, read, sha
from cross_hug import MANIFEST, XOUT

sys.path.insert(0,str(PACKAGE/"src"))
from dlc_scope import require


def launch(split,stages):
    job,host=require()
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(devices)!=16 or len(set(devices))!=16 or not all(devices):
        raise ValueError("Requires an actual 16-card allocation")
    logdir=XOUT/"node"/job/(split+"-"+"-".join(stages))
    logdir.mkdir(parents=True,exist_ok=True)
    cases=[r for r in read(MANIFEST)["rows"] if r["split"]==split]
    def work(rank):
        with (logdir/f"rank-{rank:02d}.log").open("ab") as log:
            for stage in stages:
                command=["bash",str(Path(__file__).with_name("cross_hug.sh")),stage,"--split",split,
                         "--rank",str(rank),"--shards","16"]
                subprocess.run(command,cwd=PACKAGE,env={**os.environ,"CUDA_VISIBLE_DEVICES":devices[rank]},
                               stdout=log,stderr=log,check=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(work,range(16)))
    receipt={"split":split,"job":job,"host":host,"devices":devices,"stages":stages,
             "manifest_sha256":sha(MANIFEST),"required_cases":len(cases)}
    if "evaluate" in stages:
        pairs={r["id"]:sha(XOUT/"six-world"/(r["id"]+".json")) for r in cases}
        receipt["native_tables"]=pairs
    (logdir/"completion.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("development","confirmation"))
    p.add_argument("--stages",nargs="+",choices=("render","infer","evaluate"),default=["render","infer","evaluate"])
    args=p.parse_args()
    launch(args.split,args.stages)
