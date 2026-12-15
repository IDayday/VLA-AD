"""Post-freeze diagnostic component substitutions. Both substitutions use evaluation-only labels."""

import numpy as np
from threadpoolctl import threadpool_limits

from motion_within_pair import advantages,outcome,tree
from motion_within_pair_data import OUT,load,native_menu,read,subset,write


def one(dev,dest,tag):
    with np.load(OUT/(tag+"-predictions.npz")) as f:
        assert np.array_equal(f["id"],dest["id"])
        u=f["signed_reference"]
        deployed=f["choice_reference"]
    estimate=np.zeros((len(dest["id"]),2))
    for fold in np.unique(dest["fold"]):
        take=dest["fold"]==fold
        src=subset(dev,dev["fold"]!=fold)
        assert not set(src["group"])&set(dest["group"][take])
        estimate[take]=tree(src["static"],advantages(src)).predict(dest["static"][take])
    p=np.clip((u+1)/2,0,1)
    def combine(cond):
        return (1-p)*cond[:,0,None]+p*cond[:,1,None]>0
    assert np.array_equal(combine(estimate),deployed)
    real=advantages(dest)
    optimal=real>0
    true_class=estimate>0
    true_values=combine(real)
    static_best=dest["scores"].mean(1).max(1)
    reversal=np.prod(real,axis=1)<0
    mode=np.prod(estimate,axis=1)<0
    proper=np.all(true_class==optimal,axis=1)
    groups,inv=np.unique(dest["group"],return_inverse=True)
    n=len(groups)
    w=np.random.default_rng(91381).multinomial(n,np.full(n,1/n),size=5000)
    ns=np.bincount(inv)
    def ci(val):
        q=(w@np.bincount(inv,weights=val))/(w@ns)
        return [float(np.mean(val)),*np.quantile(q,[.025,.975]).tolist()]
    vals={}
    for name,action in [("deployed",deployed),("oracle_class_fitted_values",true_class),
                        ("learned_class_oracle_values",true_values),("both_oracles",optimal)]:
        v=outcome(dest,action)
        vals[name]={"score":ci(v),"minus_best_static":ci(v-static_best),
                    "minus_deployed":ci(v-outcome(dest,deployed)),
                    "switches":int(np.count_nonzero(action[:,0]!=action[:,1])),
                    "both_right_on_reversal":int(np.sum(np.all(action==optimal,axis=1)&reversal))}
    return {"cases":len(inv),"groups":n,"physical_reversals":int(reversal.sum()),
            "learned_conditional_values_predict_reversal":int(mode.sum()),
            "true_reversals_with_correct_conditional_signs":int(np.sum(proper & reversal)),
            "raw_motion_threshold_split_pairs":int(np.sum((u[:,0]>0)!=(u[:,1]>0))),
            "p_fast_history_median":float(np.median(p[:,1])),
            "p_slow_history_median":float(np.median(p[:,0])),
            "p_fast_minus_slow":ci(p[:,1]-p[:,0]),"decomposition":vals}


def main():
    dev=load("constant",{0,1,2});test=load("constant",{4})
    shift=load("endpoints",{0,1,2,3,4})
    out={}
    for native in (False,True):
        base=native_menu(dev) if native else dev
        for cohort,data in [("constant-fold4",test),("endpoints-all",shift),("endpoints-fold4",subset(shift,shift["fold"]==4))]:
            tag=("native-" if native else "")+cohort
            out[tag]=one(base,native_menu(data) if native else data,tag)
    write(OUT/"postfreeze-component-substitutions.json",{
        "purpose":"Exploratory diagnosis after confirming the fixed models. Oracle substitutions cannot be deployed.",
        "results":out})


if __name__=="__main__":
    with threadpool_limits(1):main()
