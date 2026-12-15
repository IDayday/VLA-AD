"""Which temporal policies convert observable motion into better four-cell decisions?"""

import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from feedback_data import save_arrays,save_json
from motion_observed import collect
from motion_price import OUT,experts,grouped_interval,outcome,subset


def run(args):
    source=collect("constant",args.channels)
    dest=source if args.profile=="constant" else collect("endpoints",args.channels)
    include_qwen=args.channels in ("lean_vla","lite_vla","vla","fusion")
    include_flow=args.channels in ("tracker","lite","lite_vla","fusion")
    choices={}
    for name in ("learned","point_logistic","paired_logistic","shuffled_logistic"):
        selected=np.zeros((len(dest["id"]),2),dtype=int)
        static=np.zeros(len(selected),dtype=int)
        for f in np.unique(dest["fold"]):
            ix=dest["fold"]==f
            sd,h=experts(subset(source,source["fold"]!=f),subset(dest,ix),name)
            static[ix]=sd>0
            selected[ix]=h
        choices[name]=selected
    choices["trained_static"]=np.repeat(static[:,None],2,axis=1)
    for k in (("physics","flow_rule","firstlast","last_two") if include_flow else ()):
        choices[k]=dest[k]
    if include_qwen:
        choices["native_quantized"]=dest["native"]
        choices["native_static_quantized"]=np.repeat(dest["native_default"][:,None],2,axis=1)
    choices["continue"]=np.zeros_like(selected)
    choices["yield"]=np.ones_like(selected)
    choices["oracle"]=dest["r"].argmax(2)
    folder=OUT/f"experts-{args.channels}-{args.profile}"
    save_arrays(folder/"choices.npz",id=dest["id"],group=dest["group"],fold=dest["fold"],**choices)
    summary={}
    for key,ix in (("all_group_oof",np.ones(len(static),dtype=bool)),("reserved_fold4",dest["fold"]==4)):
        dd=subset(dest,ix)
        g=dd["group"]
        n=len(np.unique(g))
        weights=np.random.default_rng(91171).multinomial(n,np.full(n,1/n),size=2000)
        def ci(v):return grouped_interval(g,v,weights)
        fixed=dd["r"].mean(1).max(1)
        oracle=dd["r"].max(2).mean(1)
        d=dd["r"][:,:,1]-dd["r"][:,:,0]
        reversal=(d[:,0]*d[:,1])<0
        out={"cases":int(ix.sum()),"groups":n,"strict_reversals":int(reversal.sum()),
             "physical_opportunity_pp":ci(oracle-fixed),"best_static_pp":ci(fixed),
             "perfect_history_pp":ci(oracle),"methods":{}}
        learned_static=outcome(dd["r"],choices["trained_static"][ix])
        for k,a in choices.items():
            a=a[ix]
            h=outcome(dd["r"],a)
            gain=h-fixed
            out["methods"][k]={"score_pp":ci(h),"minus_best_fixed_pp":ci(gain),
               "minus_trained_static_pp":ci(h-learned_static),"contact_rate":ci(outcome(dd["contact"],a)),
               "potential_progress_metres":ci(dd["metres"][np.arange(len(a))[:,None],a].mean(1)),
               "safe_progress_metres":ci(np.mean(
                   (~dd["contact"][np.arange(len(a))[:,None],np.arange(2)[None,:],a])
                   *dd["metres"][np.arange(len(a))[:,None],a],axis=1)),
               "responded":int((a[:,0]!=a[:,1]).sum()),
               "both_right_on_reversal":int(np.all(a[reversal]==dd["r"][reversal].argmax(2),axis=1).sum()),
               "unnecessary_switch_nonreversal":int(((a[:,0]!=a[:,1])&~reversal).sum())}
        for a,b in (("paired_logistic","point_logistic"),("paired_logistic","shuffled_logistic")):
            out[a+"_minus_"+b+"_pp"]=ci(outcome(dd["r"],choices[a][ix])-outcome(dd["r"],choices[b][ix]))
        summary[key]=out
    save_json(folder/"summary.json",summary)
    print(folder,summary["all_group_oof"]["methods"]["learned"]["score_pp"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channels",choices=("lean_vla","lite","tracker","fusion","lite_vla","vla"),required=True)
    p.add_argument("--profile",choices=("constant","endpoints"),default="constant")
    with threadpool_limits(limits=1):run(p.parse_args())
