"""Transfer a history-acquisition rule across controlled traffic priors without new rollout labels."""

import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from feedback_data import save_json,save_arrays
from motion_observed import collect
from motion_price import (OUT, choose_top, experts, grouped_interval, matched_random, model,
                          source_crossfit, subset)

PRIORS=(.15,.35,.5,.65,.85)
TRAIN_PRIORS=(.35,.5,.65)


def mixture(x,p):
    return p*x[:,0]+(1-p)*x[:,1]


def price(d,c,p):
    return (mixture(c,p)-np.abs(mixture(d,p)))/2


def weighted_outcome(r,policy,p):
    if policy.ndim==1:policy=np.repeat(policy[:,None],2,axis=1)
    value=r[np.arange(len(r))[:,None],np.arange(2)[None,:],policy]
    return mixture(value,p)


def fold_prediction(src,test,expert):
    _,h_source=source_crossfit(src,expert)
    _,h_test=experts(src,test,expert)
    d=src["r"][:,:,1]-src["r"][:,:,0]
    c=(2*h_source-1)*d
    x=src["static"]
    z=test["static"]
    dhat=model(x,d).predict(z)
    chat=model(x,c).predict(z)
    scalar=model(x,price(d,c,.5)).predict(z)
    generic_x=np.concatenate([np.column_stack((x,np.full(len(x),p))) for p in TRAIN_PRIORS])
    generic_y=np.concatenate([price(d,c,p) for p in TRAIN_PRIORS])
    generic=model(generic_x,generic_y)
    # Strong cell-wise regressor: the same four raw outcomes and two realized expert outcomes.
    # The additive scene reward is not removed before fitting this baseline.
    y=src["r"]
    observed=y[np.arange(len(y))[:,None],np.arange(2)[None,:],h_source]
    cell_model=model(x,np.column_stack((y.reshape(len(y),4),observed)))
    raw=cell_model.predict(z)
    raw_values=raw[:,:4].reshape(-1,2,2)
    out={}
    for p in PRIORS:
        r_gate=mixture(raw[:,4:],p)-mixture(raw_values,p).max(1)
        estimated_d=mixture(dhat,p)
        rules={
            "conditional_moments":price(dhat,chat,p),"unchanged_balanced_gate":scalar,
            "generic_conditioned_gate":generic.predict(np.column_stack((z,np.full(len(z),p)))),
            "raw_cell_outcome_regression":r_gate,"static_uncertainty":-np.abs(estimated_d),
        }
        out[p]=(estimated_d>0,h_test,rules)
    return out


def run(args):
    source=collect("constant",args.channels)
    evalset=source if args.profile=="constant" else collect(args.profile,args.channels)
    if args.development:
        source=subset(source,source["fold"]<3)
        evalset=subset(evalset,evalset["fold"]<3)
    all_pred={}
    for f in np.unique(evalset["fold"]):
        ix=evalset["fold"]==f
        src=subset(source,source["fold"]!=f)
        test=subset(evalset,ix)
        if set(src["group"]) & set(test["group"]):raise ValueError("Shared reconstruction")
        pred=fold_prediction(src,test,args.expert)
        for p,(st,h,rules) in pred.items():
            flat={"static":st.astype(int),"history":h,**rules}
            for name,val in flat.items():
                k=f"{p}_{name}"
                if k not in all_pred:
                    all_pred[k]=np.empty((len(evalset["id"]),)+val.shape[1:],dtype=val.dtype)
                all_pred[k][ix]=val
    r=evalset["r"]
    output={}
    for name,idx in (("all_group_oof",np.ones(len(r),dtype=bool)),("reserved_fold4",evalset["fold"]==4)):
        if not idx.any():continue
        dd=subset(evalset,idx)
        ng=len(set(dd["group"]))
        weights=np.random.default_rng(29883).multinomial(ng,np.full(ng,1/ng),size=2000)
        def summary(v):return grouped_interval(dd["group"],v,weights)
        out={}
        for p in PRIORS:
            st=all_pred[f"{p}_static"][idx]
            act=all_pred[f"{p}_history"][idx]
            static=weighted_outcome(r[idx],st,p)
            hist=weighted_outcome(r[idx],act,p)
            oracle=mixture(r[idx].max(2),p)
            fixed=mixture(r[idx],p).max(1)
            target=hist-fixed
            methods={}
            for key,values in all_pred.items():
                if not key.startswith(f"{p}_"):continue
                gate=key.split("_",1)[1]
                if gate in ("static","history"):continue
                score=values[idx]
                mask=np.zeros(len(st),dtype=bool)
                for ff in np.unique(dd["fold"]):
                    sel=dd["fold"]==ff
                    mask[sel]=choose_top(score[sel],.5,dd["id"][sel])
                realised=np.where(mask,hist,static)
                methods[gate]=(realised,{"value_pp":summary(realised),
                    "price_mae_pp":summary(np.abs(score-target)) if gate!="static_uncertainty" else None,
                    "minus_random_pp":summary(realised-matched_random(static,hist,mask,dd["fold"]))})
            sv=methods["conditional_moments"][0]
            for g in methods:
                methods[g][1]["conditional_moments_minus_this_pp"]=summary(sv-methods[g][0])
            out[str(p)]={"best_fixed_pp":summary(fixed),"perfect_history_pp":summary(oracle),
                         "intrinsic_opportunity_pp":summary(oracle-fixed),"expert_unique_value_pp":summary(target),
                         "default_pp":summary(static),"full_pp":summary(hist),
                         "half_budget":{g:s[1] for g,s in methods.items()}}
        output[name]={"scenes":int(idx.sum()),"groups":ng,"prior_slow":out}
    dest=OUT/f"prior-{args.channels}-{args.expert}-{args.profile}{'-dev' if args.development else ''}"
    save_arrays(dest/"predictions.npz",id=evalset["id"],group=evalset["group"],**all_pred)
    save_json(dest/"summary.json",output)
    print(dest,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channels",choices=("lean_vla","lite_vla","vla","lite","tracker","fusion","geometry_upper"),required=True)
    ap.add_argument("--expert",choices=("learned","physics","flow_rule","native","perfect","point_logistic",
                                        "paired_logistic","shuffled_logistic"),default="learned")
    ap.add_argument("--profile",choices=("constant","endpoints"),default="constant")
    ap.add_argument("--development",action="store_true")
    args=ap.parse_args()
    with threadpool_limits(limits=1):run(args)
