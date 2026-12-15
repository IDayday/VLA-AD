"""Compare real DLC native tables and all baseline outcomes with two original DSW checks."""
import argparse
from unittest.mock import patch
from pathlib import Path
import hug_runner
from hug_board import select
from hug_truth import configure
from study_common import TASK,digest,load,save


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rank",type=int,required=True)
    p.add_argument("--run",required=True)
    args=p.parse_args()
    core=configure(args.rank)
    for r in select("development",args.rank,16):
        dest=hug_runner.OUT/"development"/(r["id"]+".json")
        cache=TASK/"tmp/hug-accept"/args.run
        if dest.exists():
            with patch.object(hug_runner,"OUT",cache):
                hug_runner.case_run(core,r,args.rank,"development")
            actual=load(cache/"development"/dest.name)
            ref=load(dest)
            if any(actual["methods"][k]["values"]!=v["values"] or actual["methods"][k]["n_queries"]!=v["n_queries"] for k,v in ref["methods"].items()):
                raise ValueError("Frozen DSW and DLC native outcomes disagree")
            independent=True
        else:
            hug_runner.case_run(core,r,args.rank,"development")
            actual=load(dest)
            independent=False
        if not actual["all_tables_agree"]:raise ValueError(f"Internal correctness mismatch on {r['id']}")
        save(cache/f"rank-{args.rank:02}.json",{"id":r["id"],"rank":args.rank,"status":"passed",
             "n_native_labels":actual["methods"]["exhaustive"]["n_queries"],"independent_rerun":independent,"sha":digest(dest)})
