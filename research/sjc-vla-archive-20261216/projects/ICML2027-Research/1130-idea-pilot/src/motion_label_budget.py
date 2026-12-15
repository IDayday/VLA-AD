"""Compare matched counterfactual collection to more distinct, unpaired states at equal simulation cost."""

import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from feedback_data import save_arrays,save_json
from motion_observed import collect
from motion_price import OUT,choose_top,experts,grouped_interval,model,outcome,subset


def run(args):
    data=collect("constant",args.channels)
    testdata=data if args.profile=="constant" else collect("endpoints",args.channels)
    splits=range(5)
    rows=[]
    for fold in splits:
        base=np.isin(data["fold"],[(fold+1)%5,(fold+2)%5])
        gate=~base & (data["fold"]!=fold)
        source,targets=subset(data,base),subset(data,gate)
        test=subset(testdata,testdata["fold"]==fold)
        _,source_h=experts(source,targets,args.expert)
        static,test_h=experts(source,test,args.expert)
        signed=targets["r"][:,:,1]-targets["r"][:,:,0]
        hsign=2*source_h-1
        test_static=outcome(test["r"],(static>0).astype(int))
        test_history=outcome(test["r"],test_h)
        true_price=test_history-test["r"].mean(1).max(1)
        n=len(targets["id"])//2
        if n<3:raise ValueError("Insufficient training contexts")
        results={}
        for rep in range(args.repeats):
            rng=np.random.default_rng(43231+1009*fold+rep)
            # 4n high-fidelity calls for either study design.
            ordered=rng.permutation(len(targets["id"]))[:2*n]
            paired=ordered[:n]
            unpaired=ordered
            w=rng.integers(0,2,size=2*n)
            x,z=targets["static"],test["static"]
            pd=signed[paired]
            pc=(hsign[paired]*pd).mean(1)
            pm=pd.mean(1)
            paired_raw=(pc-np.abs(pm))/2
            with_m=model(x[paired],pm).predict(z)
            with_c=model(x[paired],pc).predict(z)
            solo=signed[unpaired,w]
            solo_m=model(x[unpaired],solo).predict(z)
            solo_c=model(x[unpaired],hsign[unpaired,w]*solo).predict(z)
            scores={
                "paired_price":model(x[paired],paired_raw).predict(z),
                "paired_moments":(with_c-np.abs(with_m))/2,
                "unpaired_moments":(solo_c-np.abs(solo_m))/2,
            }
            for name,s in scores.items():
                chosen=choose_top(s,.5,test["id"])
                val=np.where(chosen,test_history,test_static)
                results.setdefault(name,[]).append(val)
                results.setdefault("error_"+name,[]).append(np.abs(true_price-s))
        row={"id":test["id"],"group":test["group"],"fold":test["fold"]}
        row.update({k:np.stack(v).mean(0) for k,v in results.items()})
        rows.append(row)
    dataout={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    tag=f"label-budget-{args.channels}-{args.expert}-{args.profile}"
    save_arrays(OUT/tag/"per-state.npz",**dataout)
    summary={"repeats":args.repeats,"sampling":"4 labels on n paired states vs 2 labels on 2n distinct states",
             "expert_supervision":"two common source folds, excluded from gate data and evaluation"}
    for name,idx in [("all_group_oof",np.ones(len(dataout["fold"]),bool)),("reserved_fold4",dataout["fold"]==4)]:
        g=dataout["group"][idx]
        ng=len(np.unique(g))
        weights=np.random.default_rng(6172).multinomial(ng,np.full(ng,1/ng),size=2000)
        def ci(a):return grouped_interval(g,a,weights)
        out={k:ci(v[idx]) for k,v in dataout.items() if k not in ("id","group","fold")}
        for k in ("paired_price","paired_moments"):
            out[k+"_minus_unpaired_pp"]=ci(dataout[k][idx]-dataout["unpaired_moments"][idx])
        out["cases"]=len(g)
        out["reconstructions"]=ng
        summary[name]=out
    save_json(OUT/tag/"summary.json",summary)
    print(tag,summary["all_group_oof"]["paired_price_minus_unpaired_pp"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels",default="lean_vla")
    parser.add_argument("--expert",default="learned")
    parser.add_argument("--profile",choices=("constant","endpoints"),default="constant")
    parser.add_argument("--repeats",type=int,default=8)
    with threadpool_limits(limits=1):run(parser.parse_args())
