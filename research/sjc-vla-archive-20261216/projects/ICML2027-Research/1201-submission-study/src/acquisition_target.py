"""Adaptive query-by-certificate under the intact outer geometry model.

Prefer a feasible table with fewest failures. Ask only members of its shortest
distinguishing certificate until the guess is contradicted, then replan. The
preference influences query order alone. Hard predictions are universal.
"""
from types import SimpleNamespace
import numpy as np
from acquisition import local_bills
from acquisition_exact import minimum_certificate


def feasible_reference(state):
    active=state.alive
    local=state.local[active]
    weights=state.weights[active]
    # Minimize total failures; select the modal local word for remaining ties.
    # h is selected by posterior mass after its minimum-loss tie is resolved.
    count=state.model.bits.sum(axis=1)
    candidate=np.where(local>0,count[None,None,:],state.model.worlds+1)
    least=candidate.min(axis=2)
    preferred=np.where(candidate==least[:,:,None],local,-1.).argmax(axis=2)
    total=least.sum(axis=1)
    h=np.argmax(np.where(total==total.min(),weights,-1))
    return state.model.bits[preferred[h]].T


def conditioned_model(state):
    active=state.alive
    return SimpleNamespace(worlds=state.model.worlds,actions=state.model.actions,bits=state.model.bits,
                           representatives=state.model.representatives[active],local=state.local[active])


def target_policy(model,query,budget=None):
    state=model.start()
    events,plans=[],[]
    remaining=set()
    cap=model.worlds*model.actions if budget is None else budget
    while state.unknown.any() and len(events)<cap:
        if not remaining:
            target=feasible_reference(state)
            certificate=minimum_certificate(conditioned_model(state),target)
            remaining={tuple(pair) for pair in certificate["cells_wa"]}
            plans.append({"after_queries":len(events),"target":target.tolist(),"minimum":len(remaining)})
        remaining={q for q in remaining if state.unknown[q[1],q[0]]}
        if not remaining:
            raise ValueError("certificate exhausted while ambiguity remains")
        def priority(q):
            w,a=q
            proposed=bool(target[w,a])
            st,_=state.observe(w,a,proposed)
            # A correct reference will cost exactly its certificate length.
            # Order tests to close as many marginal ambiguities as possible
            # on this optimistic branch; deterministic world/action tie break.
            return (int(st.unknown.sum()),int((st.weights>0).sum()),a,w)
        w,a=min(remaining,key=priority)
        bit=query(w,a)
        if not isinstance(bit,(bool,np.bool_)):
            raise ValueError("target-certificate policy requires deterministic non-refusing oracle")
        events.append([w,a,int(bit)])
        state=state.observe(w,a,bit)[0]
        if state is None:
            raise AssertionError("unknown query must have two feasible branches")
        remaining.discard((w,a))
        if bit!=target[w,a]:
            remaining.clear()
    labels=np.where(state.unknown,-1,state.can1).T
    return {"events":events,"plans":plans,"labels":labels.tolist()}
