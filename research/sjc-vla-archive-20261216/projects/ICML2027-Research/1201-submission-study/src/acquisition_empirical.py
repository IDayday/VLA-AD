"""Leave-reconstruction-out planning prior for semantically aligned old menus.

Historical complete tables admitted by the present geometry supply point masses
inside its support. The diffuse full-support model always has positive weight.
No historical control or label with the current reconstruction ID is admitted.
"""
from copy import copy
import argparse
import numpy as np

from acquisition import Model, independent_policy, replay
from acquisition_dev import BOARDS, OLD, OUT, TASK, foreground, geometry, load, save
from acquisition_exact import class_prior,solve_tree,tree_path
from acquisition_target import target_policy


from acquisition_api import empirical_prior

def go(menu):
    folder=OLD/"results"/("world-bit-confirm" if menu=="confirm_qwen5" else "world-bit-transport")
    bind=load(folder/"binding.json")
    data=[load(p) for p in sorted((OUT/menu).glob("*.json"))]
    rows=[]
    names={}
    for c in data:
        names[c["id"]]=load(OLD/c["receipt_path"])["actions"]
    for c in data:
        y=np.asarray(c["truth_from_archived_native_receipt"])
        row=next(r for r in bind["sample"] if r["id"]==c["id"])
        with np.load(OLD/c["public_input_path"]) as d:
            indices=np.arange(y.shape[1]) if menu=="confirm_qwen5" else row["dedup"][menu]["canonical"]
            paths,speeds=d["local_xy_yaw"][indices,1:],d["speed"]
        geometry.TIMES=np.arange(1,17)*.25
        g=foreground(paths,speeds)
        base=Model(g,c["eligible"])
        others=[o for o in data if o["group"]!=c["group"] and names[o["id"]]==names[c["id"]]]
        oracle=lambda w,a:bool(y[w,a])
        results={}
        for mix in (.5,.9,.99):
            m,n=empirical_prior(base,[o["truth_from_archived_native_receipt"] for o in others],mix)
            counts={}
            for policy in ("independent_bayes","lookahead","gbs","ec2"):
                ds=independent_policy(m,oracle) if policy=="independent_bayes" else replay(m,oracle,policy)
                if not np.array_equal(ds["labels"],y):
                    raise ValueError("prior changed logical output")
                counts[policy]=len(ds["events"])
            if y.size<=10:
                tree=solve_tree(class_prior(m))
                counts["bayes_tree"]=len(tree_path(tree,y)["bayes_q"])
            results[str(mix)]=counts
        rows.append({"id":c["id"],"group":c["group"],"admitted_historical_reconstructions":n,
                     "available_historical_reconstructions":len(others),"calls":results})
    save(TASK/"results/acquisition-empirical"/(menu+".json"),rows)
    print(menu,{m:{p:sum(r["calls"][m][p] for r in rows) for p in rows[0]["calls"][m]} for m in rows[0]["calls"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("menu",choices=BOARDS)
    go(parser.parse_args().menu)
