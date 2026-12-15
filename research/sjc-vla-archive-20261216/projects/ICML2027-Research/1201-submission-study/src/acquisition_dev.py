"""CPU replay of the three *previously inspected* exhaustive native-bit receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from acquisition import Model, independent_policy, replay
from acquisition_exact import class_prior, minimum_certificate, solve_tree, tree_path


TASK = Path(__file__).resolve().parents[1]
OLD = TASK.parent / "1130-idea-pilot"
sys.path.insert(0, str(OLD/"src"))
from world_bit_transport import geometry, model as foreground, policy as old_policy
OUT = TASK/"results/acquisition-development"
BOARDS = ("qwen5","confirm_qwen5","mixed26")


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(menu,row):
    is_confirm = menu == "confirm_qwen5"
    folder = OLD / "results" / ("world-bit-confirm" if is_confirm else "world-bit-transport")
    ident = row["id"]
    archive = folder/"inputs"/(ident+".npz")
    sub = Path() if is_confirm else Path(menu)
    receipt_path = folder/"cases"/sub/(ident+".json")
    native = load(receipt_path)
    raw = folder/"private-oracle"/sub/ident/"exhaustive.json"
    reference = native["strategies"]["exhaustive"]
    if (sha(raw) != reference.get("private_oracle_sha256",reference.get("private_sha256")) or
        sha(archive) != row.get("numeric_inputs_sha256",row.get("input_sha256"))):
        raise ValueError("archived native receipt or public input no longer matches its recorded hash")
    with np.load(archive) as d:
        indices = np.arange(len(d["local_xy_yaw"])) if is_confirm else row["dedup"][menu]["canonical"]
        start = perf_counter()
        geometry.TIMES = np.arange(1,17)*.25
        g = foreground(d["local_xy_yaw"][indices,1:],d["speed"])
        geom_seconds = perf_counter()-start
    eligibility = native["route_success_excluded"]
    m=Model(g,eligibility)
    y = np.full(g.shape[:2],-1,int)
    for e in load(raw):
        if y[e["world"],e["action"]] != -1 or type(e["failed"]) is not bool:
            raise ValueError("malformed native-bit archive")
        y[e["world"],e["action"]]=e["failed"]
    for e in reference["labels"]:
        if y[e["world"],e["action"]] != e["failed"]:
            raise ValueError("private and public receipts disagree")
    if (y<0).any():
        raise ValueError("incomplete exhaustive file")
    oracle = lambda w,a: bool(y[w,a])
    results={}
    for label in ("independent_bayes","fixed","gbs","ec2","lookahead"):
        start=perf_counter()
        if label=="independent_bayes":
            data=independent_policy(m,oracle)
        else:
            data=replay(m,oracle,label)
        data["seconds_cpu_replay_elapsed"]=perf_counter()-start
        data["calls"]=len(data["events"])
        data["errors"]=int(np.count_nonzero(np.asarray(data["labels"])!=y))
        results[label]=data
    for shared,order in [(False,"fixed"),(True,"safe_first"),(False,"safe_first")]:
        result=old_policy(g,eligibility,oracle,shared,order)
        label=f"{'shared' if shared else 'independent'}_{order}_pilot"
        results[label]={"calls":len(result["events"]),"errors":sum(e["failed"] != oracle(e["world"],e["action"]) for e in result["labels"])}
    start=perf_counter()
    certificate=minimum_certificate(m,y)
    certificate["seconds_cpu_replay_elapsed"]=perf_counter()-start
    trees=None
    if y.size<=10:
        start=perf_counter()
        tree=solve_tree(class_prior(m))
        trees={k:v for k,v in tree.items() if not isinstance(v,np.ndarray)}
        trees["seconds_cpu_replay_elapsed"]=perf_counter()-start
        for k,events in tree_path(tree,y).items():
            results[k]={"events":events,"calls":len(events),"errors":0}
    return {"menu":menu,"id":ident,"group":row["group"],"truth_from_archived_native_receipt":y.tolist(),
            "raw_native_sha256":sha(raw),"public_input_sha256":sha(archive),
            "raw_native_path":str(raw.relative_to(OLD)),"public_input_path":str(archive.relative_to(OLD)),
            "receipt_path":str(receipt_path.relative_to(OLD)),"receipt_sha256":sha(receipt_path),
            "grid_cells":g.shape[-1],"signature_classes":len(m.weights),"eligible":eligibility,
            "strict_clock_geometry_seconds":geom_seconds,"policies":results,"min_certificate":certificate,"trees":trees}


def run(menu):
    root=OLD/"results"/("world-bit-confirm" if menu=="confirm_qwen5" else "world-bit-transport")
    rows=load(root/"binding.json")["sample"]
    for row in rows:
        record=case(menu,row)
        save(OUT/menu/(row["id"]+".json"),record)
        print(menu,row["id"],record["signature_classes"],{k:x["calls"] for k,x in record["policies"].items()},
              record["min_certificate"]["minimum"],flush=True)


def summarize():
    result={}
    for menu in BOARDS:
        cases=[load(p) for p in sorted((OUT/menu).glob("*.json"))]
        if not cases:
            continue
        cases.sort(key=lambda c:c["id"])
        for c in cases:
            out=c["min_certificate"]["minimum"]
            if any(e["calls"]<out or e["errors"] for e in c["policies"].values()):
                raise ValueError("invalid recovered table or lower bound")
        ds={k:sum(c["policies"][k]["calls"] for c in cases) for k in cases[0]["policies"]}
        ds.update({"minimum_certificate":sum(c["min_certificate"]["minimum"] for c in cases),
                   "exhaustive":sum(np.asarray(c["truth_from_archived_native_receipt"]).size for c in cases)})
        result[menu]={"cases":len(cases),"calls":ds,"all_policy_mismatches":0,
                      "n_groups":len({c["group"] for c in cases}),"group_ids":[c["group"] for c in cases],
                      "tree_prior_bayes_expected": None if not cases[0]["trees"] else sum(c["trees"]["bayes_value"] for c in cases),
                      "tree_minimax_worst": None if not cases[0]["trees"] else sum(c["trees"]["worst_value"] for c in cases)}
    save(OUT/"summary.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("board",choices=[*BOARDS,"summary"])
    args=parser.parse_args()
    summarize() if args.board=="summary" else run(args.board)
