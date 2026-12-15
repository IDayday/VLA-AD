"""Time decision identification on 15 pre-selected independent two-family panels."""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
from dlc_scope import require
from study_common import TASK,digest,load,save


if __name__=="__main__":
    job,host=require()
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError("Expected a real 16-device allocation")
    requested=load(TASK/"inputs/cross-acquisition/strategy-lock.json")["live"]
    workers=min(len(requested),len(devices))
    folder=TASK/"logs/cross-query-live"/job
    folder.mkdir(parents=True,exist_ok=True)
    def run(rank):
        with (folder/f"rank-{rank}.log").open("ab") as log:
            subprocess.run(["bash","src/cross_query_run.sh","actual","--split","confirmation","--rank",str(rank),"--shards",str(workers)],
                           cwd=TASK,env={**os.environ,"CUDA_VISIBLE_DEVICES":devices[rank]},stdout=log,stderr=log,check=True)
    with ThreadPoolExecutor(workers) as pool:list(pool.map(run,range(workers)))
    receipts={i:digest(TASK/"results/cross-acquisition/actual"/(i+".json")) for i in requested}
    save(folder/"completion.json",{"job":job,"host":host,"ranks":workers,"receipts":receipts})
