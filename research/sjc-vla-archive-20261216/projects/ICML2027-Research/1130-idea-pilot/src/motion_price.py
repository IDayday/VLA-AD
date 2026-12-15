"""Cross-fitted pricing of history, including data- and model-matched acquisition baselines."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from feedback_data import TASK,save_arrays,save_json
from motion_observed import collect
from motion_head import fit_head

OUT=TASK/("results/motion-learning-qwen-menu" if os.environ.get("MOTION_ACTION_MENU")=="qwen"
          else "results/motion-learning")
BUDGETS=(0.25,0.5,0.75)


def subset(d,idx):
    return {k:v[idx] for k,v in d.items()}


def model(x,y):
    reg=ExtraTreesRegressor(n_estimators=112,min_samples_leaf=3,max_depth=7,
                            max_features=1.0,n_jobs=1,random_state=6131)
    reg.fit(x,y)
    return reg


def experts(src, dest, history_expert):
    d=src["r"][:,:,1]-src["r"][:,:,0]
    static=model(src["static"],d.mean(1))
    sd=static.predict(dest["static"])
    if history_expert=="learned":
        x=src["temporal"]
        temporal=model(x.reshape(-1,x.shape[-1]),d.ravel())
        z=dest["temporal"]
        hd=temporal.predict(z.reshape(-1,z.shape[-1])).reshape(len(sd),2)
        choice=hd>0
    elif history_expert.endswith("_logistic"):
        temporal=fit_head(src["temporal"],d,history_expert)
        choice=temporal.predict(dest["temporal"])>0
    elif history_expert=="perfect":
        choice=dest["r"].argmax(2)
    else:
        choice=dest[history_expert]
    return sd,choice.astype(int)


def outcome(r,choices):
    n=len(r)
    if choices.ndim==1:
        choices=np.broadcast_to(choices[:,None],(n,2))
    return r[np.arange(n)[:,None],np.arange(2)[None,:],choices].mean(1)


def source_crossfit(src,history_expert):
    # The label for a learned expert must come from a model that did not train on this drive.
    sd=np.empty(len(src["id"]))
    choice=np.zeros((len(sd),2),dtype=int)
    for fold in np.unique(src["fold"]):
        ix=src["fold"]==fold
        sd[ix],choice[ix]=experts(subset(src,~ix),subset(src,ix),history_expert)
    return sd,choice


def opportunity(r):
    return r.max(2).mean(1)-r.mean(1).max(1)


def gate_values(src,dest,history_expert):
    weak,source_h=source_crossfit(src,history_expert)
    sd,hist=experts(src,dest,history_expert)
    mean=src["r"].mean(1)
    best=mean.max(1)
    h=outcome(src["r"],source_h)
    price=h-best
    signed=src["r"][:,:,1]-src["r"][:,:,0]
    capability=((2*source_h-1)*signed).mean(1)
    static_adv=signed.mean(1)
    if not np.allclose(price,(capability-np.abs(static_adv))/2,atol=1e-9):
        raise ValueError("Four-cell history-specific value identity failed")
    weak_a=weak>0
    ri=np.arange(len(src["id"]))
    x,z=src["static"],dest["static"]
    def predict(y): return model(x,y).predict(z)
    gap=best[:,None]-mean
    estimated_gap=predict(gap)
    cur=(sd>0).astype(int)
    static_row=np.arange(len(cur))
    static_phys=dest["static_physics"]
    physical_opp=opportunity(static_phys)
    price_pred=predict(price)
    cap_pred=predict(capability)
    physical_limit=(predict(np.abs(signed).mean(1))-np.abs(sd))/2
    action_cond=predict(h[:,None]-mean)
    # A direct strong-baseline model sees the actual four-cell labels too.
    direct_current=predict(h-mean[ri,weak_a.astype(int)])
    permutation=np.random.default_rng(1731).permutation(len(src["id"]))
    shuffle_mean=(src["r"][:,0]+src["r"][permutation,1])/2
    reward_parts=src["r"][ri[:,None],np.arange(2)[None,:],source_h]
    shuffled_price=predict((reward_parts[:,0]+reward_parts[permutation,1])/2-shuffle_mean.max(1))
    gates={"evidence_value":price_pred, "reprice_static":price_pred+estimated_gap[static_row,cur],
           "moment_price":(cap_pred-np.abs(sd))/2,"moment_proceed":(cap_pred+sd)/2,
           "moment_yield":(cap_pred-sd)/2,"moment_physical_limit":physical_limit,
           "moment_native":(cap_pred-(2*dest["native_default"]-1)*sd)/2,
           "action_conditional":action_cond[static_row,cur], "direct_current":direct_current,
           "direct_old_proceed":predict(h-mean[:,0]),"direct_old_yield":predict(h-mean[:,1]),
           "direct_old_native":predict(h-mean[ri,src["native_default"]]),
           "direct_old_static_ttc":predict(h-mean[ri,src["stopped_prior_default"]]),
           "reprice_proceed":price_pred+estimated_gap[:,0],"reprice_yield":price_pred+estimated_gap[:,1],
           "physical_opportunity_target":predict(opportunity(src["r"])),
           "static_uncertainty":-np.abs(sd),"static_physics_prior":physical_opp,
           "shuffled_worlds":shuffled_price}
    return cur,hist,gates


def choose_top(score,budget,ids):
    # Equal-score cases are ordered by input ID hash, never by outcome or world identity.
    tie=np.asarray([hashlib.sha256(("tie:"+str(i)).encode()).digest() for i in ids],dtype="S32")
    order=np.lexsort((tie,-score))
    mask=np.zeros(len(score),dtype=bool)
    mask[order[:round(budget*len(order))]]=True
    return mask


def matched_random(default,history,mask,fold):
    """Expected return if the same number of calls in each evaluated batch were random."""
    fraction=np.zeros(len(mask))
    for f in np.unique(fold):
        selected=fold==f
        fraction[selected]=mask[selected].mean()
    return default+fraction*(history-default)


def online_confirm(source,dest,history_expert,tag):
    fit=subset(source,source["fold"]<3)
    calibration=subset(source,source["fold"]==3)
    test=subset(dest,dest["fold"]==4)
    if not len(calibration["id"]) or not len(test["id"]):
        return
    if set(fit["group"]) & (set(calibration["group"])|set(test["group"])):
        raise ValueError("Calibration/deployment drive leakage")
    both={k:np.concatenate((calibration[k],test[k])) for k in calibration}
    st,h,price=gate_values(fit,both,history_expert)
    n=len(calibration["id"])
    static=outcome(test["r"],st[n:])
    history=outcome(test["r"],h[n:])
    size=len(set(test["group"]))
    weights=np.random.default_rng(64313).multinomial(size,np.full(size,1/size),size=2000)
    def interval(v):return grouped_interval(test["group"],v,weights)
    output={}
    for b in BUDGETS:
        output[str(b)]={}
        all_values={}
        for name,v in price.items():
            q=float(np.quantile(v[:n],1-b))
            mask=v[n:]>q
            value=np.where(mask,history,static)
            all_values[name]=value
            net=value-static-mask.mean()*(history-static)
            output[str(b)][name]={"threshold":q,"query_fraction":float(mask.mean()),
                                  "mean_score_pp":float(value.mean()),
                                  "score_interval":interval(value),
                                  "minus_static_pp":interval(value-static),
                                  "minus_random_interval":interval(net),
                                  "minus_random_at_actual_fraction_pp":float(net.mean())}
        for baseline in ("static_uncertainty","action_conditional","direct_current"):
            output[str(b)]["moment_price"]["minus_"+baseline+"_pp"]=interval(
                all_values["moment_price"]-all_values[baseline])
    save_json(OUT/tag/"online-calibration.json",{
        "fit_folds":[0,1,2],"calibration_fold":3,"deployment_fold":4,
        "calibration_cases":n,"deployment_cases":len(static),
        "deployment_drives":len(set(test["group"])),"strict_greater_on_ties":True,
        "learned_static_pp":float(static.mean()),"full_history_pp":float(history.mean()),"quotas":output})


def grouped_interval(groups,values,weights):
    _,inv=np.unique(groups,return_inverse=True)
    sums=np.bincount(inv,weights=values)
    denom=np.bincount(inv)
    boot=(weights@sums)/(weights@denom)
    return {"mean":float(np.mean(values)),"ci95":np.quantile(boot,[.025,.975]).tolist()}


def summarize(dest,records,tag):
    ix_all=np.arange(len(dest["id"]))
    payload={}
    for population,idx in (("all_group_oof",ix_all),("reserved_fold4",ix_all[dest["fold"]==4])):
        if len(idx)==0: continue
        d=subset(dest,idx)
        st=records["default"][idx]
        hist=records["history"][idx]
        r=d["r"]
        fixed=r.mean(1)
        static=outcome(r,st)
        history=outcome(r,hist)
        n=len(static)
        ng=len(np.unique(d["group"]))
        rng=np.random.default_rng(60325)
        w=rng.multinomial(ng,np.full(ng,1/ng),size=2000)
        def metric(v): return grouped_interval(d["group"],v,w)
        summaries={
            "n":n,"reconstructions":ng,"positive_opportunity":int((opportunity(r)>1e-7).sum()),
            "physical_opportunity_pp":metric(opportunity(r)),
            "model_unique_history_pp":metric(history-fixed.max(1)),
            "static_oracle_pp":metric(fixed.max(1)),"perfect_history_pp":metric(r.max(2).mean(1)),
            "always_proceed_pp":metric(fixed[:,0]),"always_yield_pp":metric(fixed[:,1]),
            "learned_default_pp":metric(static),"full_history_pp":metric(history),
            "full_minus_default_pp":metric(history-static),
            "full_history_contact_rate":metric(outcome(d["contact"],hist)),
            "default_contact_rate":metric(outcome(d["contact"],st)),
            "history_sensitive_pairs":int(np.sum(hist[:,0]!=hist[:,1])),"budgets":{}}
        for b in BUDGETS:
            # Evaluate an exact service quota per held-out batch. An online threshold is a separate endpoint.
            masks={}
            for name,s in records.items():
                if not name.startswith("price_"):continue
                s=s[idx]
                m=np.zeros(n,dtype=bool)
                for fold in np.unique(d["fold"]):
                    selected=d["fold"]==fold
                    m[selected]=choose_top(s[selected],b,d["id"][selected])
                masks[name[6:]]=m
            actual=float(next(iter(masks.values())).mean())
            reference=matched_random(static,history,next(iter(masks.values())),d["fold"])
            values={}
            for name,m in masks.items():
                result=np.where(m,history,static)
                values[name]={
                    "value_pp":metric(result),"minus_random_pp":metric(result-reference),
                    "contact_rate":metric(np.where(m,outcome(d["contact"],hist),outcome(d["contact"],st))),
                    "mean_selected_opportunity":float(opportunity(r)[m].mean()),
                    "nonreversal_fraction_among_calls":float((opportunity(r)[m]<1e-7).mean()),
                }
            for name in ("evidence_value","moment_price","reprice_static","action_conditional"):
                for base in ("direct_current","direct_old_yield","direct_old_native","direct_old_static_ttc",
                             "static_uncertainty","static_physics_prior","action_conditional"):
                    diff=(masks[name].astype(float)-masks[base].astype(float))*(history-static)
                    values[name]["minus_"+base+"_pp"]=metric(diff)
            swaps={}
            for old_name,default_column,matched in (("proceed",0,"direct_old_proceed"),("yield",1,"direct_old_yield")):
                old=fixed[:,default_column]
                swaps[old_name]={}
                for name in ("evidence_value","moment_"+old_name,"reprice_"+old_name,matched,
                             "direct_current","static_uncertainty"):
                    value=np.where(masks[name],history,old)
                    swaps[old_name][name]=metric(value)
            summaries["budgets"][str(b)]={"actual_fraction":actual,"random_pp":metric(reference),
                                          "designs":values,"fixed_default_sensitivity":swaps}
        payload[population]=summaries
    save_json(OUT/tag/"summary.json",payload)
    print(tag,{k:(v["n"],round(v["learned_default_pp"]["mean"],2),
                  round(v["full_history_pp"]["mean"],2),round(v["physical_opportunity_pp"]["mean"],2))
               for k,v in payload.items()},flush=True)


def run(args):
    source=collect("constant",args.channels,not args.partial)
    dest=source if args.profile=="constant" else collect(args.profile,args.channels,not args.partial)
    if args.development:
        source=subset(source,source["fold"]<3)
        dest=subset(dest,dest["fold"]<3)
    tag=(f"{args.channels}-{args.expert}-{args.profile}"+("-partial" if args.partial else "")
         +("-dev" if args.development else ""))
    out={}
    valid=np.zeros(len(dest["id"]),dtype=bool)
    for f in np.unique(dest["fold"]):
        source_ix=source["fold"]!=f
        eval_ix=dest["fold"]==f
        if len(np.unique(source["fold"][source_ix]))<2:
            raise ValueError("More independent source folds are required")
        if set(source["group"][source_ix]) & set(dest["group"][eval_ix]):
            raise ValueError("Reconstruction leakage")
        batch=subset(dest,eval_ix)
        st,h,prices=gate_values(subset(source,source_ix),batch,args.expert)
        known={"default":st,"history":h,**{"price_"+k:v for k,v in prices.items()}}
        for name,value in known.items():
            if name not in out: out[name]=np.empty((len(dest["id"]),)+value.shape[1:],dtype=value.dtype)
            out[name][eval_ix]=value
        valid[eval_ix]=True
    if not valid.all():raise ValueError("Unfilled predictions")
    save_arrays(OUT/tag/"predictions.npz",id=dest["id"],group=dest["group"],fold=dest["fold"],**out)
    summarize(dest,out,tag)
    if not args.development:
        online_confirm(source,dest,args.expert,tag)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels",choices=("vla","tracker","fusion","lite","lite_vla","lean_vla","geometry_upper"),required=True)
    parser.add_argument("--expert",choices=("learned","physics","flow_rule","firstlast","last_two","native","perfect",
                                            "point_logistic","paired_logistic","shuffled_logistic"),default="learned")
    parser.add_argument("--profile",choices=("constant","endpoints"),default="constant")
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--development",action="store_true")
    args=parser.parse_args()
    if args.expert=="native" and args.channels not in ("vla","fusion","lite_vla","lean_vla"):parser.error("Missing native feature channel")
    if args.expert=="physics" and args.channels=="vla":parser.error("Missing tracker for a physics-only expert")
    if args.expert=="flow_rule" and args.channels not in ("lite","lite_vla","fusion","tracker"):
        parser.error("Missing observed flow")
    with threadpool_limits(limits=1):run(args)
