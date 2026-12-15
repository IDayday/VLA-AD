"""Small exhaustive cross-checks of closure, witness pairs, certificates, EC2 and the analytic family."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import numpy as np

from acquisition import Model,local_bills,local_optimal
from acquisition_exact import class_prior,minimum_certificate,solve_tree,tree_path

ROOT=Path(__file__).resolve().parents[1]


def risk_tree(state,policy):
    if not state.unknown.any():
        return 0.
    q=state.select(policy)
    return 1+sum(p*risk_tree(child,policy) for child,p in [state.observe(*q,b) for b in (False,True)])


def hidden(worlds,actions,p):
    f=np.ones((worlds,actions,worlds),int)
    for w in range(worlds):
        f[w,:,w]=-1
    model=Model(f,p_background=p)
    exact=actions+(1-p**actions)*(worlds-1)*(.5+p/(1-p))
    isolated=actions*(p*worlds+(1-p)*(worlds+1)/2)
    d={"worlds":worlds,"actions":actions,"p":p,"analytic_joint":exact,"analytic_isolated":isolated,
       "all_failure_worst":worlds*actions,"zero_present_certificate":actions}
    @lru_cache(None)
    def different_dp(ns):
        if all(i==actions for i in ns):
            return 0.
        normalizer=sum(p**i for i in ns)
        costs=[]
        for j,i in enumerate(ns):
            if i==actions:
                continue
            q=(1-p)*p**i/normalizer
            next_ns=list(ns)
            next_ns[j]+=1
            costs.append(1+q*(actions-i-1)+(1-q)*different_dp(tuple(sorted(next_ns))))
        return min(costs)
    d["counts_state_optimal"]=different_dp((0,)*worlds)
    assert np.isclose(d["counts_state_optimal"],exact)
    if worlds*actions<=10:
        tree=solve_tree(class_prior(model))
        assert np.isclose(tree["bayes_value"],exact) and tree["worst_value"]==worlds*actions
        d["generic_exact_bayes"]=tree["bayes_value"]
    if actions<=4:
        for policy in ("fixed","ec2","gbs","lookahead"):
            d[policy]=risk_tree(model.start(),policy)
    return d


def random_checks():
    rng=np.random.default_rng(10119)
    stats={"instances":0,"prefixes":0,"target_certs":0,"concrete_rivals_checked":0}
    for sample in range(25):
        w,a,h=(2,3,3) if sample%2 else (3,2,3)
        f=rng.integers(-1,2,(w,a,h)); groups=rng.integers(0,2,(a,w))
        m=Model(f,background_groups=groups)
        prior=class_prior(m)
        support=np.flatnonzero(prior>0)
        bits=((support[:,None]>>np.arange(w*a))&1)
        # Independent direct enumeration of each local word with independent B groups.
        direct=np.zeros_like(prior)
        for hi in range(h):
            local=[]
            for ai in range(a):
                patterns=np.zeros(1<<w)
                groups_a,inv=np.unique(groups[ai],return_inverse=True)
                mixed=np.flatnonzero(f[:,ai,hi]==0)
                for b in product((False,True),repeat=len(groups_a)):
                    for s in product((False,True),repeat=len(mixed)):
                        fg=f[:,ai,hi]==1
                        fg[mixed]=s
                        output=fg|np.asarray(b)[inv]
                        patterns[int(output@(1<<np.arange(w)))]+=2.**-(len(b)+len(s))
                local.append(patterns)
            ix=np.arange(len(prior))
            likelihood=np.ones(len(prior))
            for ai in range(a):
                likelihood*=local[ai][(ix>>(ai*w))&((1<<w)-1)]
            direct+=likelihood/h
        assert np.allclose(prior,direct)
        tree=solve_tree(prior)
        avg=0; worst=0
        for i,y_code in enumerate(support):
            y=bits[i].reshape(a,w).T
            paths=tree_path(tree,y)
            avg+=prior[y_code]*len(paths["bayes_q"])
            worst=max(worst,len(paths["minimax_q"]))
        assert np.isclose(avg,tree["bayes_value"]) and worst==tree["worst_value"]
        for y_code in rng.choice(support,size=2):
            y=(((y_code>>np.arange(w*a))&1).reshape(a,w).T)
            delta=support[support!=y_code]^y_code
            expect=min(i.bit_count() for i in range(1<<(w*a)) if ((delta&i)!=0).all())
            result=minimum_certificate(m,y)
            assert result["minimum"]==expect
            for cut in result["hitting_constraints"]:
                v=sum(k<<(i*w) for i,k in enumerate(cut["rival"]["action_words"]))
                assert prior[v]>0 and (int(y_code)^v)==int(cut["difference_mask"])
                stats["concrete_rivals_checked"]+=1
            stats["target_certs"]+=1
            st=m.start(); present=np.ones(len(support),bool)
            for _ in range(3):
                ids=support[present];prob=prior[ids]; prob/=prob.sum()
                has0=(bits[present]==0).any(axis=0);has1=(bits[present]==1).any(axis=0)
                assert np.array_equal(st.unknown,(has0&has1).reshape(a,w))
                options=[(int(wi),int(ai)) for ai,wi in np.argwhere(st.unknown)]
                for wi,ai in options:
                    for bit in (False,True):
                        wr=st.witness(wi,ai,bit)
                        code=sum(int(t)<<(j*w) for j,t in enumerate(wr["action_words"]))
                        assert code in ids and (code>>(ai*w+wi))&1==bit
                if not options:
                    break
                def ec2(q):
                    wi,ai=q
                    obs=(ids>>(ai*w+wi))&1
                    remaining=0.
                    for b in (0,1):
                        weights=prob[obs==b]
                        remaining+=weights.sum()*(weights.sum()**2-np.sum(weights**2))
                    return round(float(remaining),12)
                assert st.select("ec2")==min(options,key=ec2)
                assert np.allclose(local_bills(st.marginal,m.bits),[local_optimal(p,m.bits)[0] for p in st.marginal])
                q=options[rng.integers(len(options))]; wi,ai=q
                st=st.observe(*q,bool(y[q]))[0];present &= bits[:,ai*w+wi]==y[q]
                stats["prefixes"]+=1
        stats["instances"]+=1
    return stats


if __name__=="__main__":
    result={"random_brute_force":random_checks(),"hidden_world":[hidden(w,a,p) for w,a in
            ((2,4),(3,3),(6,3),(6,12)) for p in (.2,.5,.8)]}
    dest=ROOT/"results/acquisition-validation.json"
    dest.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
