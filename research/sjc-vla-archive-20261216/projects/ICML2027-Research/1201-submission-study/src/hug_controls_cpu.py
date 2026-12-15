"""Prepare physical controls on CPU in the official controller environment."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
from pathlib import Path
import subprocess
from hug_board import DIRECTORY,select
from study_common import TASK,digest,save


def main(split,workers):
    def rank(i):
        folder=TASK/"logs/hug-cpu-controls"
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/f"{split}-{i:02}.log").open("ab") as log:
            subprocess.run(["bash","src/hug_run.sh","decode","prepare","--split",split,"--rank",str(i),"--shards",str(workers)],
              cwd=TASK,env={**os.environ,"CUDA_VISIBLE_DEVICES":""},stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(workers) as pool:list(pool.map(rank,range(workers)))
    rows=select(split)
    files={r["id"]:digest(DIRECTORY/"controls"/(r["id"]+".json")) for r in rows}
    save(TASK/"results/hug-controls"/(split+".json"),{"status":"complete","n":len(rows),"files":files})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","confirmation"))
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args();main(a.split,a.workers)
