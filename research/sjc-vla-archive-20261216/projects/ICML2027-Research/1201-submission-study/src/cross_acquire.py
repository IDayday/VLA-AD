"""Exact and budgeted decision supervision on a held-out two-family VLA menu."""
import argparse
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from acquisition_api import QuerySession,build_model
from acquisition_lazy_decision import next_query as lazy_next
from decision_policy import answer,choose,local_model,possible,priority_from_progress
from hug_board import DIRECTORY,select
from hug_choice import full_table
from hug_geometry import geometry_states
from hug_runner import POLICIES,data_for
from hug_truth import NativeOracle,configure,route_public,world_tracks
from study_common import PILOT,TASK,arrays,digest,load,save,stable_hash

sys.path.append(str(PILOT/"src"))
XROOT=TASK/"results/nuscenes/cross-hug"
INPUT=TASK/"inputs/cross-acquisition"
OUT=TASK/"results/cross-acquisition"
LOCK=INPUT/"strategy-lock.json"
DESIGN=TASK/"notes/cross-family-acquisition.md"
DECISION=("lazy","information","class_edge","ordered","gbs")
BUDGETS=(0,1,2,4,8,16)


def packet(r):
    from native_il_action_menu import localize
    from world_pair_physics import controls_for_native,rollout_ego
    ident=r["id"]
    source=XROOT/"actions"/(ident+".json")
    c,d,_,_,qwen=data_for(r)
    target=INPUT/(ident+".npz")
    binding={"qwen_sha":qwen["controls_sha256"],"alpa_sha":digest(source),"code":digest(__file__)}
    if not target.with_suffix(".json").exists():
        start=d["world_poses"][0,0]
        new=load(source)["actions"]
        controls=np.stack([controls_for_native(np.asarray(act["native_trajectory_forward_left_yaw"][:50],np.float32),start,4.) for act in new])
        all_u=np.concatenate([d["controls"],controls])
        tracks=np.stack([rollout_ego(start,u) for u in all_u])
        canon=[]
        for i,u in enumerate(all_u):
            if not any(np.array_equal(u,all_u[j]) for j in canon):canon.append(i)
        alias=[next(j for j,i in enumerate(canon) if np.array_equal(u,all_u[i])) for u in all_u]
        ego=tracks[canon]
        _,eligible,margin=route_public(c,ego)
        arrays(target,controls=all_u[canon],ego=ego,local=np.stack([localize(p,start) for p in ego]),
               travel=d["displacement"],eligible=eligible,canonical=canon,alias=alias,margin=margin)
        save(target.with_suffix(".json"),{**binding,"file_sha":digest(target)},immutable=True)
    receipt=load(target.with_suffix(".json"))
    if any(receipt.get(k)!=v for k,v in binding.items()) or digest(target)!=receipt["file_sha"]:
        raise ValueError("Two-family public packet changed")
    with np.load(target,allow_pickle=False) as z:return c,{k:z[k] for k in z.files}


def labels(r):
    native=load(XROOT/"six-world"/(r["id"]+".json"))
    if not native["all_white_match"]:raise ValueError("Alpamayo native/white-box disagreement")
    return np.concatenate((full_table(r),native["values"]),axis=1)


def walk(model,priority,policy,query):
    state=model.start()
    costs=model.bits.sum(axis=1)
    events=[]
    partial={}
    elapsed=monotonic()
    while True:
        feasible=possible(state,priority)
        if not len(feasible):raise ValueError("All winning hypotheses removed")
        est=state.marginal@costs
        prediction=int(np.lexsort((priority,est.round(12)))[0])
        n=len(events)
        if n in BUDGETS:partial[str(n)]={"selected":prediction,"certified":len(feasible)==1}
        if len(feasible)==1:
            win=int(feasible[0])
            for b in BUDGETS:
                if b>=n:partial[str(b)]={"selected":win,"certified":True}
            break
        w,a=lazy_next(state,priority) if policy=="lazy" else choose(state,priority,policy,feasible)
        bit=query(w,a)
        if not isinstance(bit,(int,np.integer,bool,np.bool_)) or int(bit) not in (0,1):
            raise ValueError("Invalid simulator response")
        events.append([int(w),int(a),int(bit)])
        state=state.observe(w,a,bool(bit))[0]
        if state is None:raise ValueError("Observation outside supported geometry class")
    return {"winner":win,"events":events,"count":n,"anytime":partial,"wall_s":monotonic()-elapsed}


def priors(r,first,dev):
    return [labels(x)[:,first] for x in dev if x["id"]!=r["id"]]


def replay_case(r,dev,smoke=False):
    dest=OUT/("smoke" if smoke else "replay")/r["split"]/(r["id"]+".json")
    c,d=packet(r)
    first=d["canonical"]
    paid=priors(r,first,dev)
    public_t=monotonic()
    model=build_model(geometry_states(d["local"],d["travel"]),eligible=d["eligible"],historical_tables=paid or None)
    prep_s=monotonic()-public_t
    truth=labels(r)
    y=truth[:,first]
    if not np.array_equal(y[:,d["alias"]],truth):raise ValueError("Control alias has different native feedback")
    pr=priority_from_progress(d["local"][:,-1,0])
    actions={}
    tables={}
    callback=lambda w,a:int(y[w,a])
    for k in POLICIES:
        q=QuerySession(model=model,policy=k)
        while (ask:=q.next_query()) is not None:q.observe(*ask,callback(*ask))
        if not np.array_equal(q.labels(),y):raise ValueError("Wrong full table")
        tables[k]=q.count_queries
    for family,m in (("local",local_model(model)),("joint",model)):
        for k in DECISION:
            res=walk(m,pr,k,callback)
            if res["winner"]!=answer(y,pr):raise ValueError(f"Wrong winner {family}/{k}")
            actions[family+"/"+k]=res
    rec={"id":r["id"],"group":r["group"],"dataset":r["dataset"],"code":digest(__file__),
         "public_model":model.metadata,"public_preparation_s":prep_s,"public_features_sha":digest(INPUT/(r["id"]+".npz")),
         "first":first.tolist(),"alias":d["alias"].tolist(),"risk_per_slot":truth.sum(axis=0).tolist(),
         "risk_per_unique":y.sum(axis=0).tolist(),"winner":int(first[answer(y,pr)]),
         "progress_per_slot":d["local"][d["alias"],-1,0].tolist(),
         "worlds_rescued_by_new_family":int(((truth[:,:8].min(axis=1)==1)&(truth[:,8:].min(axis=1)==0)).sum()),
         "full_queries":tables,"decision":actions}
    save(dest,rec)
    return rec


def register():
    dev=select("development")
    recs=[replay_case(r,dev) for r in dev]
    best={}
    choices={}
    for family in ("local","joint"):
        keys=[family+"/"+s for s in DECISION]
        counts={s:sum(v["decision"][s]["count"] for v in recs) for s in keys}
        best[family]=min(keys,key=counts.get)
        choices[family]=counts
    costs=np.stack([v["risk_per_slot"] for v in recs]).sum(axis=0)
    save(LOCK,{"code":digest(__file__),"contract":digest(DESIGN),"source":[r["id"] for r in dev],
         "best":best,"loo_totals":choices,"fixed_slot":int(np.argmin(costs)),
         "live":[r["id"] for r in select("confirmation")[::4]]},immutable=True)


def actual_case(r,dev,core,smoke=False):
    lock=({"best":{"local":"local/lazy","joint":"joint/lazy"}} if smoke else load(LOCK))
    if not smoke and (lock["code"]!=digest(__file__) or lock["contract"]!=digest(DESIGN)):
        raise ValueError("Two-family decisions do not match the frozen lock")
    c,d=packet(r)
    pr=priority_from_progress(d["local"][:,-1,0])
    hist=priors(r,d["canonical"],dev)
    t=monotonic()
    m=build_model(geometry_states(d["local"],d["travel"]),eligible=d["eligible"],historical_tables=hist or None)
    models={"local":local_model(m),"joint":m}
    prep_s=monotonic()-t
    oracle=NativeOracle(core,c,d["controls"],d["ego"],world_tracks(c,d["travel"]),TASK/"tmp/cross-choice"/r["id"])
    out={}
    try:
        for family in sorted(models,key=lambda f:stable_hash("cross-live",r["id"],f)):
            events=[]
            def query(w,a):
                event=oracle.run(w,a)
                events.append({"w":w,"a":a,**event})
                return event["bit"]
            policy=lock["best"][family].split("/")[1]
            ans=walk(models[family],pr,policy,query)
            out[family]={**ans,"actual_events":events,"policy":policy}
        y=labels(r)[:,d["canonical"]]
        if any(v["winner"]!=answer(y,pr) for v in out.values()):raise ValueError("Actual query decision changed")
        save(OUT/("smoke-live" if smoke else "actual")/(r["id"]+".json"),{"id":r["id"],"methods":out,
             "public_preparation_s":prep_s,"scene_setup_s":oracle.setup_seconds})
    finally:oracle.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("register","actual","replay"))
    p.add_argument("--split",choices=("development","confirmation"),default="confirmation")
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.stage=="register":register()
    else:
        dev=select("development",limit=1 if args.smoke else None)
        rows=select(args.split,limit=1 if args.smoke else None)
        if args.stage=="actual" and not args.smoke:
            eligible_ids=set(load(LOCK)["live"])
            rows=[r for r in rows if r["id"] in eligible_ids]
        core=configure(args.rank) if args.stage=="actual" else None
        for r in rows[args.rank::args.shards]:
            if args.stage=="replay":replay_case(r,dev,args.smoke)
            else:actual_case(r,dev,core,args.smoke)
