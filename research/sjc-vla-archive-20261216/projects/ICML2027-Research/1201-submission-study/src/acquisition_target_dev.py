"""Evaluate the optimistic minimum-certificate policy using old native receipts."""
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np

from acquisition import Model
from acquisition_dev import BOARDS, OLD, OUT, TASK, geometry, foreground, load, save
from acquisition_target import target_policy


def go(menu):
    folder=OLD/"results"/("world-bit-confirm" if menu=="confirm_qwen5" else "world-bit-transport")
    bind=load(folder/"binding.json")
    rows=[]
    for p in sorted((OUT/menu).glob("*.json")):
        c=load(p)
        y=np.asarray(c["truth_from_archived_native_receipt"])
        row=next(r for r in bind["sample"] if r["id"]==c["id"])
        with np.load(OLD/c["public_input_path"]) as d:
            indices=np.arange(y.shape[1]) if menu=="confirm_qwen5" else row["dedup"][menu]["canonical"]
            paths,speeds=d["local_xy_yaw"][indices,1:],d["speed"]
        geometry.TIMES=np.arange(1,17)*.25
        g=foreground(paths,speeds)
        start=perf_counter()
        record=target_policy(Model(g,c["eligible"]),lambda w,a:bool(y[w,a]))
        elapsed=perf_counter()-start
        if not np.array_equal(record["labels"],y):
            raise ValueError("native receipt mismatch")
        local=[]
        for a in range(y.shape[1]):
            datum=target_policy(Model(g[:,a:a+1],c["eligible"][a:a+1]),lambda w,unused:bool(y[w,a]))
            if not np.array_equal(datum["labels"],y[:,a:a+1]):
                raise ValueError("local native receipt mismatch")
            local.append(datum)
        rows.append({"id":c["id"],"group":c["group"],"shared":record,"local":local,
                     "seconds_shared_model_and_policy":elapsed,"shared_calls":len(record["events"]),
                     "local_calls":sum(len(d["events"]) for d in local)})
        print(menu,c["id"],rows[-1]["shared_calls"],rows[-1]["local_calls"],round(elapsed,3),flush=True)
    save(TASK/"results/acquisition-optimistic"/(menu+".json"),rows)
    print("total",menu,sum(r["shared_calls"] for r in rows),sum(r["local_calls"] for r in rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("menu",choices=BOARDS)
    go(parser.parse_args().menu)
