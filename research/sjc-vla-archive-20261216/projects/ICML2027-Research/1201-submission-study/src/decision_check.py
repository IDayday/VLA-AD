"""Check winner support, joint probabilities, information policies against explicit finite tables."""
from itertools import product
import numpy as np
from acquisition_api import build_model
from decision_policy import answer,identify,local_model,possible,priority_from_progress,winner_mass_and_queries
from study_common import TASK,digest,save


def explicit(state,priority):
    bits=state.model.bits
    A=len(priority)
    totals=np.zeros(A)
    totals_query=np.zeros((A,bits.shape[1],A))
    winners=set()
    for h in np.flatnonzero(state.alive):
        dist=state.local[h]
        for words in product(*(np.flatnonzero(row>0) for row in dist)):
            prob=state.weights[h]*np.prod(dist[np.arange(A),words])
            table=bits[np.asarray(words)].T
            j=answer(table,priority)
            winners.add(j)
            totals[j]+=prob
            totals_query[:,:,j]+=prob*table.T
    target,query=winner_mass_and_queries(state,priority)
    assert winners==set(possible(state,priority))
    assert np.allclose(totals,target,atol=1e-11) and np.allclose(totals_query,query,atol=1e-11)


def run():
    rng=np.random.default_rng(120126)
    counts={"posterior_states":0,"complete_decisions":0}
    for _ in range(18):
        model=build_model(rng.integers(-1,2,(3,3,4)))
        for model_i in (model,local_model(model)):
            state=model_i.start()
            h=rng.choice(len(model_i.weights),p=model_i.weights)
            table=np.stack([model_i.bits[rng.choice(len(model_i.bits),p=p)] for p in model_i.local[h]],axis=1)
            priority=priority_from_progress(rng.integers(0,3,3))
            for w,a in rng.permutation(np.array(list(product(range(3),range(3)))))[:4]:
                explicit(state,priority)
                counts["posterior_states"]+=1
                state=state.observe(w,a,bool(table[w,a]))[0]
            for policy in ("ordered","gbs","class_edge","information"):
                out=identify(model_i,priority,lambda w,a:table[w,a],policy)
                assert out["winner"]==answer(table,priority)
                counts["complete_decisions"]+=1
    ambiguous=build_model(np.zeros((2,2,1),dtype=np.int8))
    refused=identify(ambiguous,np.arange(2),lambda *_:None,"ordered")
    assert refused["winner"] is None and refused["status"]=="abstained"
    for bad in (2,"0",-1,0.5):
        try:identify(ambiguous,np.arange(2),lambda *_:bad,"ordered")
        except ValueError:pass
        else:raise AssertionError("Invalid simulator reply accepted")
    save(TASK/"results/decision-arithmetic.json",{"status":"passed",**counts,"refusal_and_invalid_inputs":"passed",
         "implementation_sha256":digest(TASK/"src/decision_policy.py"),"seed":120126})
    print(counts)


if __name__=="__main__":run()
