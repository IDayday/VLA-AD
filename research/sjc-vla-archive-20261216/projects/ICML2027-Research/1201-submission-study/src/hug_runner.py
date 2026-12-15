"""Real independent HUGSIM calls for exhaustive, local, joint, and richer interfaces."""
import argparse
import itertools
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from acquisition_api import QuerySession,build_model
from hug_board import BOARD,DIRECTORY,select
from hug_geometry import geometry_states
from hug_truth import NativeOracle,configure,full_geometry,route_public,world_tracks
from study_common import PILOT,TASK,digest,load,save,stable_hash

OUT=TASK/"results/hug"
LOCK=TASK/"inputs/hug/confirmation-lock.json"
POLICIES=("local_fixed","local_optimal","fixed","gbs","ec2","lookahead")


def data_for(row):
    ident=row["id"]
    f=DIRECTORY/"controls"/(ident+".npz")
    phys=DIRECTORY/"physical"/(ident+".json")
    receipt=load(f.with_suffix(".json"))
    if receipt["controls_sha256"]!=digest(f) or receipt["physical_sha256"]!=digest(phys):
        raise ValueError("Frozen controls or physical input changed")
    with np.load(f,allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    first=np.unique(d["representative"])
    indices=[int(np.where(first==a)[0][0]) for a in d["representative"]]
    return load(phys),d,first,indices,receipt


def input_for_teacher(local,d,eligible,history):
    t=monotonic()
    states=geometry_states(local,d)
    t1=monotonic()
    model=build_model(states,eligible=eligible,historical_tables=history,empirical_mass=.9)
    timing={"geometry_s":t1-t,"model_build_s":monotonic()-t1}
    return model,timing


def acquire(model,policy,query):
    t=monotonic()
    session=QuerySession(model=model,policy=policy)
    logs=[]
    while (q:=session.next_query()) is not None:
        w,a=q
        trace=query(w,a)
        session.observe(w,a,trace["bit"])
        logs.append({"w":w,"a":a,**trace})
    elapsed=monotonic()-t
    values=session.labels()
    assert session.stop() and np.isin(values,[0,1]).all()
    return {"policy":policy,"values":values.astype(int).tolist(),"events":logs,
            "n_queries":len(logs),"all_query_s":sum(o["elapsed_s"] for o in logs),"operating_s":elapsed}


def direct_value(worlds,actions,query):
    t=monotonic()
    values=np.zeros((worlds,actions),int)
    logs=[]
    for a,w in itertools.product(range(actions),range(worlds)):
        trace=query(w,a)
        values[w,a]=trace["bit"]
        logs.append({"w":w,"a":a,**trace})
    return {"policy":"exhaustive","values":values.tolist(),"events":logs,
            "n_queries":len(logs),"all_query_s":sum(o["elapsed_s"] for o in logs),"operating_s":monotonic()-t}


def given_front(front,eligible,query):
    t=monotonic()
    values=np.asarray(front,int).copy()
    events=[]
    for a in range(values.shape[1]):
        options=np.flatnonzero(~values[:,a].astype(bool))[:1] if eligible[a] else range(values.shape[0])
        for w in options:
            trace=query(int(w),a)
            events.append({"w":int(w),"a":a,**trace})
            if eligible[a]:
                if trace["bit"]:values[:,a]=1
            else:
                values[w,a]=trace["bit"]
    return {"policy":"given_front","values":values.tolist(),"events":events,"n_queries":len(events),
            "all_query_s":sum(o["elapsed_s"] for o in events),"operating_s":monotonic()-t}


def check_mode(oracle):
    # Interleave A,B,A to detect state carried between different branches and
    # compare renderer-on against native stepping with only the pixels omitted.
    A=(0,0)
    B=(5,len(oracle.controls)-1)
    trials=[(A,False),(B,True),(A,True),(B,False)]
    rec=[oracle.run(*q,render=r) for q,r in trials]
    for i,j in ((0,2),(1,3)):
        for k in ("bit","steps","terminal","step_flags","ego_max_delta","actor_xy_yaw_max_delta","actor_footprint_max_delta"):
            if rec[i][k]!=rec[j][k]:
                raise ValueError(f"Render/reset parity failed for {k}")
    return [{"w":q[0],"a":q[1],"render":mode,**r} for (q,mode),r in zip(trials,rec)]


def method_code():
    return {p.name:digest(p) for p in (Path(__file__),*(TASK/"src"/n for n in (
        "hug_geometry.py","hug_truth.py","hug_board.py","hug_candidates.py","acquisition_api.py",
        "acquisition.py","study_common.py")))}


def register():
    rows=select("development")
    dev=[]
    for r in rows:
        p=OUT/"development"/(r["id"]+".json")
        rec=load(p)
        if rec["id"]!=r["id"] or not rec["all_tables_agree"]:
            raise ValueError("A development case needs interpretation before confirmation")
        dev.append({"id":r["id"],"path":str(p),"sha256":digest(p)})
    # Each selection is made inside the development list. Never pick a winner
    # on the sealed board. Compare joint vs local and generic vs structured.
    def sum_cost(k):
        data=[load(x["path"])["methods"][k] for x in dev]
        return sum(x["n_queries"] for x in data),sum(x["operating_s"] for x in data)
    order=lambda words:min(words,key=lambda s:(*sum_cost(s),s))
    lock={"roster_sha256":digest(BOARD),"decision_contract_sha256":digest(TASK/"notes/decision-contract.md"),
          "code":method_code(),"dev":dev,"priors":"0.9 supported development table mass, 0.1 full foreground envelope uniform",
          "local":order(("local_optimal","local_fixed")),"joint":order(("fixed","gbs","ec2","lookahead")),
          "generic":order(("gbs","ec2")),"development_query_seconds":{k:list(sum_cost(k)) for k in POLICIES}}
    save(LOCK,lock,immutable=True)
    print({k:lock[k] for k in ("joint","local","generic")},flush=True)


def histories(split,first):
    if split!="confirmation":return None,None
    lock=load(LOCK)
    if lock["code"]!=method_code() or lock["roster_sha256"]!=digest(BOARD) or lock["decision_contract_sha256"]!=digest(TASK/"notes/decision-contract.md"):
        raise ValueError("Confirmation protocol changed")
    out=[]
    for r in lock["dev"]:
        if digest(r["path"])!=r["sha256"]:raise ValueError("Development source changed")
        rec=load(r["path"])
        out.append(np.asarray(rec["methods"]["exhaustive"]["values"])[:,rec["alias"]][:,first])
    return np.asarray(out),lock


def case_run(core,r,rank,split):
    path=OUT/split/(r["id"]+".json")
    if path.exists():
        rec=load(path)
        if rec["roster_sha256"]!=digest(BOARD) or rec["code"]!=method_code():
            raise ValueError("Existing HUG receipt and current code differ")
        return
    c,d,first,aliases,inputs=data_for(r)
    ego=d["world_poses"][first]
    actors=world_tracks(c,d["displacement"])
    t=monotonic()
    spec,eligible,margin=route_public(c,ego)
    route_s=monotonic()-t
    # Fit the public model before asking the oracle any questions.
    history,lock=histories(split,first)
    model,teacher_t=input_for_teacher(d["local_xy_yaw"][first],d["displacement"],eligible,history)
    white=full_geometry(spec,ego,actors)
    oracle=NativeOracle(core,c,d["controls"][first],ego,actors,TASK/"tmp/hug-native"/r["id"])
    try:
        parity=check_mode(oracle)
        methods=list(POLICIES) if split!="confirmation" else list(dict.fromkeys((lock["local"],lock["joint"],lock["generic"],"fixed","lookahead")))
        sequence=sorted(["exhaustive","given_front",*methods],key=lambda k:stable_hash("hug-real-order-v1",r["id"],k))
        results={}
        for policy in sequence:
            if policy=="exhaustive":
                answer=direct_value(len(actors),len(first),oracle.run)
            elif policy=="given_front":
                answer=given_front(white["foreground"],eligible,oracle.run)
            else:
                answer=acquire(model,policy,oracle.run)
            results[policy]=answer
            print(r["id"],policy,answer["n_queries"],round(answer["operating_s"],2),flush=True)
        truth=np.asarray(results["exhaustive"]["values"])
        disagreement={k:int(np.count_nonzero(np.asarray(res["values"])!=truth)) for k,res in results.items()}
        disagreement["whitebox"]=int(np.count_nonzero(np.asarray(white["labels"])!=truth))
        save(path,{"id":r["id"],"group":r["group"],"dataset":r["dataset"],"split":split,
                  "roster_sha256":digest(BOARD),"code":method_code(),"candidates":inputs,
                  "full_menu_names":d["names"].tolist(),"alias":aliases,"canonical":first.tolist(),
                  "worlds":d["world_names"].tolist(),"native_source":str(oracle.step_source),"native_sha256":oracle.step_sha256,
                  "setup_seconds":oracle.setup_seconds,"route_guard_seconds":route_s,"route_min_margin_m":margin.tolist(),
                  "eligible":eligible.tolist(),"parity":parity,"whitebox":white,"public_model":model.metadata,
                  "teacher_preparation":teacher_t,"methods":results,"actual_run_order":sequence,
                  "disagreements":disagreement,"all_tables_agree":not any(disagreement.values())})
    finally:
        oracle.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("run","register"))
    p.add_argument("--split",choices=("development","confirmation"),default="development")
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    if args.stage=="register":register()
    else:
        core=configure(args.rank)
        for r in select(args.split,args.rank,args.shards,args.limit):
            case_run(core,r,args.rank,args.split)
