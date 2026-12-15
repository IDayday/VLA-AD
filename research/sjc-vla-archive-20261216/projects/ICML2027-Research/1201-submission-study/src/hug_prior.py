"""Development-only EM prior over the public physical layout; logical support is retained."""
import argparse
import warnings
import numpy as np
from acquisition_api import build_model,QuerySession
from acquisition_lazy_decision import identify as lazy
from decision_policy import answer,local_model,priority_from_progress
from hug_board import DIRECTORY,select
from hug_choice import full_table
from hug_geometry import geometry_states
from hug_runner import data_for
from hug_truth import route_public
from study_common import TASK,arrays,digest,load,save

OUT=TASK/"results/hug-geometry-prior"


def public(r):
    c,d,first,aliases,_=data_for(r)
    p=d["local_xy_yaw"][first]
    eligible=route_public(c,d["world_poses"][first])[1]
    return geometry_states(p,d["displacement"]),eligible,first,priority_from_progress(p[:,-1,0])


def likelihood(r):
    s,eligible,first,_=public(r)
    y=full_table(r)[:,first]
    s=s[:,eligible]
    y=y[:,eligible]
    q=(~((s!=0)&(s!=(2*y[:,:,None]-1))).any(axis=0))*np.exp2(-(s==0).sum(axis=0))
    always=y.all(axis=0)[:,None]
    return q,always


def estimate(examples,steps=30):
    h=examples[0][0].shape[1]
    weights=np.full(h,1/h)
    p=.5
    trace=[]
    for _ in range(steps):
        expected_h=np.zeros(h)
        exposed=0
        expected_b=0.
        ll=0.
        for fg,full in examples:
            factor=(1-p)*fg+p*full
            with np.errstate(divide="ignore"):
                logh=np.log(weights)+np.log(factor).sum(axis=0)
            mx=logh.max()
            if not np.isfinite(mx):raise ValueError("True native table not in stated geometry support")
            posterior=np.exp(logh-mx)
            z=posterior.sum()
            posterior/=z
            ll+=mx+np.log(z)
            expected_h+=posterior
            pb=np.divide(p*full,factor,out=np.zeros_like(factor),where=factor>0)
            expected_b+=float((pb@posterior).sum())
            exposed+=len(full)
        weights=(expected_h+1/h)/(len(examples)+1)
        p=(1+expected_b)/(2+exposed)
        trace.append(float(ll))
    assert np.isclose(weights.sum(),1) and np.min(weights)>0 and 0<p<1
    return weights,p,trace


def train(smoke):
    rows=select("development",limit=2 if smoke else None)
    dst=OUT/("smoke" if smoke else "final")
    dataset=[likelihood(r) for r in rows]
    w,pb,trace=estimate(dataset)
    target=dst/"prior.npz"
    arrays(target,weights=w,p_background=pb)
    save(dst/"receipt.json",{"source_rows":[r["id"] for r in rows],"mean_p_background":pb,
         "sha256":digest(target),"code":digest(__file__),"design":digest(TASK/"notes/geometry-prior.md"),"likelihood":trace})


def test(r,smoke):
    dst=OUT/("smoke" if smoke else "final")
    ref=load(dst/"receipt.json")
    if ref["sha256"]!=digest(dst/"prior.npz") or ref["code"]!=digest(__file__):raise ValueError("Calibrated prior changed")
    states,eligible,first,priority=public(r)
    if smoke:
        others=[x for x in select("development",limit=2) if x["id"]!=r["id"]]
        weights,pb,_=estimate([likelihood(x) for x in others])
    else:
        if r["id"] in ref["source_rows"]:raise ValueError("Prior fitted to a target reconstruction")
        with np.load(dst/"prior.npz",allow_pickle=False) as z:weights=z["weights"];pb=float(z["p_background"])
    model=build_model(states,eligible=eligible,weights=weights,p_background=pb)
    # This is explicitly marked oracle-table replay; a query reveals one bit.
    y=full_table(r)[:,first]
    results={}
    for k in ("fixed","local_fixed","local_optimal","gbs","ec2","lookahead"):
        sess=QuerySession(model=model,policy=k)
        while (q:=sess.next_query()) is not None:sess.observe(*q,int(y[q]))
        if not np.array_equal(y,sess.labels()):raise ValueError(f"Wrong hard label with learned prior {k}")
        results[k]=sess.count_queries
    decisions={}
    for k,m in (("local",local_model(model)),("shared",model)):
        v=lazy(m,priority,lambda w,a:int(y[w,a]))
        if v["winner"]!=answer(y,priority):raise ValueError("Wrong winner with calibrated prior")
        decisions[k]=v["n_queries"]
    save(dst/"cases"/(r["id"]+".json"),{"id":r["id"],"group":r["group"],"methods":results,
                "decision_lazy":decisions,"real_native_calls":0,"source":"offline replay of exhaustive HUGSIM calls"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","test"))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.stage=="train":train(args.smoke)
    else:
        for r in select("development" if args.smoke else "confirmation",limit=2 if args.smoke else None):test(r,args.smoke)
