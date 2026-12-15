"""Independent case-level audit, matched strong controls, and clustered confidence intervals."""
import argparse
from collections import Counter
from pathlib import Path
from time import monotonic
import numpy as np

from acquisition_api import QuerySession
from acquisition_lazy_decision import identify as lazy
from decision_policy import answer,local_model,possible,priority_from_progress
from hug_board import DIRECTORY,select
from hug_choice import BASE,full_table
from hug_runner import LOCK,OUT,POLICIES,data_for,input_for_teacher
from hug_truth import route_public
from study_common import TASK,digest,load,save

AUDIT=TASK/"results/hug-audit"


def common_prefix(model,pr,y):
    """Both domains receive exactly the same fixed sequence, including redundant answers."""
    state=model.start()
    n=0
    for a in range(model.actions):
        for w in range(model.worlds):
            if len(possible(state,pr))==1:return n
            state=state.observe(w,a,bool(y[w,a]))[0]
            if state is None:raise ValueError("True response left physical domain")
            n+=1
    return n


def audit_row(r,fit,smoke=False):
    c,d,first,aliases,_=data_for(r)
    rec=load(OUT/r["split"]/(r["id"]+".json"))
    group=load(DIRECTORY/"recording-classes.json")["rows"][r["id"]]
    y=full_table(r)[:,first]
    ys=y.sum(axis=0)
    posed=d["local_xy_yaw"][first]
    pr=priority_from_progress(posed[:,-1,0])
    elig=route_public(c,d["world_poses"][first])[1]
    history=[full_table(v)[:,first] for v in fit if v["id"]!=r["id"]]
    m,_=input_for_teacher(posed,d["displacement"],elig,history or None)
    measured={}
    inferred={}
    for k,obj in rec["methods"].items():
        events={(v["w"],v["a"]):v for v in obj["events"]}
        if len(events)!=obj["n_queries"] or not np.array_equal(obj["values"],y):
            raise ValueError(f"Receipt count or full-table accuracy failed for {r['id']}/{k}")
        if any(ev["bit"]!=y[w,a] for (w,a),ev in events.items()):raise ValueError("Real query differs from exhaustive")
        inferred[k]={"target_positives":int(y.sum()),"inferred_positives":int(y.sum()-sum(int(v["bit"]) for v in events.values())),
                     "inferred_negatives":int(y.size-y.sum()-sum(1-int(v["bit"]) for v in events.values()))}
        extra=0 if k in ("given_front","exhaustive") else rec["route_guard_seconds"]+sum(rec["teacher_preparation"].values())
        if k=="given_front":extra=rec["route_guard_seconds"]+rec["whitebox"]["foreground_seconds"]
        measured[k]={"queries":len(events),"operating_s":obj["operating_s"],"with_preparation_s":obj["operating_s"]+extra,
                     "with_scene_setup_s":obj["operating_s"]+extra+rec["setup_seconds"]}
    start=monotonic()
    replay={}
    for k in POLICIES:
        sess=QuerySession(model=m,policy=k)
        while (q:=sess.next_query()) is not None:sess.observe(*q,int(y[q]))
        if not np.array_equal(sess.labels(),y):raise ValueError(f"Replayed wrong table {k}")
        replay[k]=sess.count_queries
        if r["split"]=="confirmation" and k in measured and measured[k]["queries"]!=sess.count_queries:
            raise ValueError("Online trace incompatible with development-only prior")
    choices={}
    population={"local":local_model(m),"shared":m}
    for family,model in population.items():
        lazy_out=lazy(model,pr,lambda w,a:y[w,a])
        if lazy_out["winner"]!=answer(y,pr):raise ValueError("Lazy baseline gave wrong action")
        choices[family+"/lazy"]=lazy_out["n_queries"]
        choices[family+"/common_prefix"]=common_prefix(model,pr,y)
    winner=answer(y,pr)
    unconstrained_min=y.shape[0]+(y.shape[1]-2)*ys[winner]+sum(pr<pr[winner]) if len(ys)>1 else 0
    return {"id":r["id"],"dataset":r["dataset"],"group":r["group"],"recording":group["recording"],
            "raw_target_count":int(y.size),"positives":int(y.sum()),"unique_actions":len(first),
            "action_risk_varies":bool(np.ptp(ys)),"same_world_actions_vary":int(np.count_nonzero(np.ptp(y,axis=1))),
            "any_prioritized_risk_tie":int((ys==ys.min()).sum())>1,"zero_query_progress_correct":int(pr.argmin())==winner,
            "zero_query_cert":len(possible(m.start(),pr))==1,"first_failure_worlds":int(ys[0]),
            "oracle_failure_worlds":int(ys.min()),"winner":int(first[winner]),"unconstrained_winner_minimum":int(unconstrained_min),
            "measured":measured,"inferred":inferred,"whitebox":rec["whitebox"],"replay":replay,"decision":choices,
            "audit_wall_s":monotonic()-start,"input_source_sha":digest(OUT/r["split"]/(r["id"]+".json"))}


def boot(numerator,denominator,records,unit="group",equal_logs=False):
    """One minus a ratio of totals, with resampling of input clusters within corpus."""
    a,b=np.asarray(numerator,float),np.asarray(denominator,float)
    rng=np.random.default_rng(12012026)
    sa,sb=np.zeros(20000),np.zeros(20000)
    parts=[]
    for ds in sorted({r["dataset"] for r in records}):
        ids=[i for i,r in enumerate(records) if r["dataset"]==ds]
        groups,inv=np.unique([records[i][unit] for i in ids],return_inverse=True)
        x=np.bincount(inv,weights=a[ids]);y=np.bincount(inv,weights=b[ids])
        if equal_logs:
            x=x/np.bincount(inv);y=y/np.bincount(inv)
        sampled=rng.integers(0,len(groups),(len(sa),len(groups)))
        sa+=x[sampled].sum(axis=1);sb+=y[sampled].sum(axis=1)
        parts.append((float(x.sum()),float(y.sum())))
    if not parts or sum(y for x,y in parts)==0:return {"n":len(records),"estimate":None}
    return {"n":len(records),"clusters":len({r[unit] for r in records}),"unit":unit,"equal_log_weight":equal_logs,
            "estimate":1-sum(x for x,y in parts)/sum(y for x,y in parts),
            "ci95":np.quantile(1-sa[sb>0]/sb[sb>0],[.025,.975]).tolist(),
            "improved":int((a<b).sum()),"tied":int((a==b).sum()),"worse":int((a>b).sum())}


def summary(split,smoke):
    rows=select(split,limit=2 if smoke else None)
    recs=[load(AUDIT/("smoke" if smoke else split)/(r["id"]+".json")) for r in rows]
    lock=None if smoke else load(LOCK)
    local="local_optimal" if smoke else lock["local"]
    shared="gbs" if smoke else lock["joint"]
    generic="gbs" if smoke else lock["generic"]
    registered=[r for r in select("development")]
    classes=load(DIRECTORY/"recording-classes.json")["rows"]
    priorlogs={classes[v["id"]]["recording"] for v in registered}
    unseen=[j for j,r in enumerate(recs) if r["recording"] not in priorlogs]
    compared={}
    def add(key,section,ka,kb,field=None):
        a=[v[section][ka] for v in recs];b=[v[section][kb] for v in recs]
        if field:a=[v[field] for v in a];b=[v[field] for v in b]
        compared[key]={"road":boot(a,b,recs),"recording":boot(a,b,recs,"recording"),
                       "equal_recording":boot(a,b,recs,"recording",True),
                       "new_recordings_only":boot([a[j] for j in unseen],[b[j] for j in unseen],[recs[j] for j in unseen],"recording")}
    add("joint_vs_local_queries","measured",shared,local,"queries")
    add("joint_vs_local_timed","measured",shared,local,"with_preparation_s")
    add("joint_vs_local_end_to_end","measured",shared,local,"with_scene_setup_s")
    add("joint_vs_generic_queries","measured",shared,generic,"queries")
    add("joint_vs_exhaustive_queries","measured",shared,"exhaustive","queries")
    add("known_front_vs_joint","measured","given_front",shared,"queries")
    add("common_order_logical_winner_compression","decision","shared/common_prefix","local/common_prefix")
    add("lazy_winner_sharing","decision","shared/lazy","local/lazy")
    result={"split":split,"engineering_smoke_only":smoke,"roads":len(recs),"recordings":len({r["recording"] for r in recs}),
            "methods":{"local":local,"joint":shared,"generic":generic},"paired":compared,
            "true_labels":sum(r["raw_target_count"] for r in recs),"true_positive":sum(r["positives"] for r in recs),
            "world_rows_with_heterogeneous_actions":sum(r["same_world_actions_vary"] for r in recs),
            "roads_with_heterogeneous_risks":sum(r["action_risk_varies"] for r in recs),
            "progress_only_correct":sum(r["zero_query_progress_correct"] for r in recs),
            "actually_zero_query_certified":sum(r["zero_query_cert"] for r in recs),
            "first_rescuable_on_risk":sum(r["first_failure_worlds"]>r["oracle_failure_worlds"] for r in recs),
            "winners":dict(Counter(str(r["winner"]) for r in recs))}
    dest=AUDIT/("smoke" if smoke else split)/"summary.json"
    save(dest,result)
    print(split,result["roads"],result["true_labels"],result["paired"]["joint_vs_local_queries"]["road"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("cases","summary"))
    p.add_argument("--split",choices=("development","confirmation"),default="confirmation")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    args=p.parse_args()
    if args.stage=="summary":summary(args.split,args.smoke)
    else:
        fit=select("development",limit=2 if args.smoke else None)
        for r in select(args.split,args.rank,args.shards,limit=2 if args.smoke else None):
            row=audit_row(r,fit,args.smoke)
            save(AUDIT/("smoke" if args.smoke else args.split)/(r["id"]+".json"),row)
