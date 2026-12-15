"""Fit decision-query order on development roads, replay the holdout, and time real policy calls."""
import argparse
from pathlib import Path
import sys
from time import monotonic
import numpy as np
from acquisition_api import build_model
from decision_policy import answer,identify,local_model,priority_from_progress
from hug_board import BOARD,select
from hug_geometry import geometry_states
from hug_runner import OUT,data_for
from hug_truth import NativeOracle,configure,route_public,world_tracks
from study_common import TASK,digest,load,save,stable_hash

BASE=TASK/"results/hug-choice"
LOCK=TASK/"inputs/hug/choice-lock.json"
METHODS=("ordered","gbs","information","class_edge")


def hashes():
    return {k:digest(TASK/"src"/k) for k in ("decision_policy.py","hug_choice.py","acquisition.py","acquisition_api.py","hug_geometry.py")}


def full_table(r):
    rec=load(OUT/r["split"]/(r["id"]+".json"))
    if not rec["all_tables_agree"]:
        raise ValueError("Source table requires an error audit")
    return np.asarray(rec["methods"]["exhaustive"]["values"])[:,rec["alias"]]


def run(r,dev,mode,core=None,rank=0,smoke=False):
    dest=BASE/(("smoke-"+hashes()["decision_policy.py"][:10]+"-"+mode) if smoke else mode)/r["split"]/(r["id"]+".json")
    if dest.exists():
        old=load(dest)
        if old["code"]!=hashes():raise ValueError("Decision script changed after receipt")
        return old
    c,d,first,aliases,_=data_for(r)
    p=d["local_xy_yaw"][first]
    e=d["world_poses"][first]
    _,eligible,_=route_public(c,e)
    pr=priority_from_progress(p[:,-1,0])
    replay_truth=full_table(r)[:,first] if mode=="replay" else None
    histories=[full_table(v)[:,first] for v in dev if v["id"]!=r["id"]]
    start=monotonic()
    m=build_model(geometry_states(p,d["displacement"]),eligible=eligible,historical_tables=histories or None)
    models={"shared":m,"local":local_model(m)}
    public_seconds=monotonic()-start
    methods={family:list(METHODS) for family in models}
    lock=None
    if r["split"]=="confirmation":
        lock=load(LOCK)
        if lock["code"]!=hashes() or lock["design_sha256"]!=digest(TASK/"notes/hug-decision.md"):
            raise ValueError("Decision lock changed")
        if mode=="actual":methods={k:[lock["main"][k]] for k in models}
    oracle=None
    if mode=="actual":
        oracle=NativeOracle(core,c,d["controls"][first],e,world_tracks(c,d["displacement"]),TASK/"tmp/hug-choice"/r["id"])
    results={}
    try:
        keys=[(family,policy) for family,policies in methods.items() for policy in policies]
        keys.sort(key=lambda q:stable_hash("choice-order-v1",r["id"],q))
        for family,policy in keys:
            traces=[]
            def query(w,a):
                if oracle is None:return replay_truth[w,a]
                tr=oracle.run(w,a)
                traces.append({"w":w,"a":a,**tr})
                return tr["bit"]
            tick=monotonic()
            result=identify(models[family],pr,query,policy)
            result["seconds"]=monotonic()-tick
            result["actual_calls"]=traces
            results[family+"/"+policy]=result
        truth=replay_truth if replay_truth is not None else full_table(r)[:,first]
        if any(res["winner"]!=answer(truth,pr) for res in results.values()):
            raise ValueError("Wrong certified driving action")
        rec={"id":r["id"],"group":r["group"],"code":hashes(),"mode":mode,"fit_reconstructions":[v["id"] for v in dev if v["id"]!=r["id"]],
             "validation_indices":first.tolist(),"aliases":aliases,"progress_m":p[:,-1,0].tolist(),"failure_worlds":truth.sum(axis=0).tolist(),
             "raw_first_failure_worlds":int(truth[:,0].sum()),"winner":answer(truth,pr),"winner_without_labels_progress_only":int(np.argmin(pr)),
             "setup_seconds":oracle.setup_seconds if oracle else None,"public_preparation_s":public_seconds,"results":results}
        save(dest,rec)
        return rec
    finally:
        if oracle is not None:oracle.close()


def register():
    rows=select("development")
    cases=[load(BASE/"replay"/"development"/(r["id"]+".json")) for r in rows]
    if any(v["code"]!=hashes() for v in cases):raise ValueError("Stale decision development")
    cost=lambda key:(sum(v["results"][key]["n_queries"] for v in cases),sum(v["results"][key]["seconds"] for v in cases))
    keys={k:min(METHODS,key=lambda s:(*cost(k+"/"+s),s)) for k in ("shared","local")}
    # One in every four heldout roads in the pre-frozen hash order receives
    # fresh two-strategy wall timing. All 57 receive complete-table query replay.
    live=select("confirmation")[::4]
    lock={"code":hashes(),"design_sha256":digest(TASK/"notes/hug-decision.md"),"main":keys,
          "actual_case_ids":[r["id"] for r in live],"roster_sha":digest(BOARD),
          "development_sha":{r["id"]:digest(BASE/"replay"/"development"/(r["id"]+".json")) for r in rows}}
    save(LOCK,lock,immutable=True)
    print(keys,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("actual","replay","register"))
    p.add_argument("--split",choices=("development","confirmation"),default="development")
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.mode=="register":
        register()
    else:
        dev=select("development",limit=2 if args.smoke else None)
        rows=select(args.split,limit=2 if args.smoke else None)
        if args.mode=="actual" and args.split=="confirmation":
            cases=set(load(LOCK)["actual_case_ids"])
            rows=[r for r in rows if r["id"] in cases]
        core=configure(args.rank) if args.mode=="actual" else None
        for r in rows[args.rank::args.shards]:
            result=run(r,dev,args.mode,core,args.rank,args.smoke)
            print(r["id"],r["split"],result["winner"],{k:v["n_queries"] for k,v in result["results"].items()},flush=True)
