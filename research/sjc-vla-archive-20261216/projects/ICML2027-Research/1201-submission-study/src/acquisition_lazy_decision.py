"""Lazy best-first winner identification for deterministic binary stress-test scores.

Use identify(model, priority, query). As a standalone JSON-lines worker, supply
a public packet {states, priority, ...build_model options...}, read {"ask":
[world,action]}, and send one Boolean/0/1 or null. Output {"result": receipt}.
"""
import json
import sys
import numpy as np

from decision_policy import possible


def next_query(state, priority):
    """Pick minimum optimistic risk, then maximum failure probability in that action."""
    counts=state.model.bits.sum(axis=1)
    possible_words=state.domains
    low=np.where(possible_words,counts,state.model.worlds+1).min(axis=1)
    action=int(np.lexsort((priority,low))[0])
    worlds=np.flatnonzero(state.unknown[action])
    if not len(worlds):
        raise ArithmeticError("a known optimistic winner would already have terminated")
    failure=state.marginal[action]@state.model.bits
    # The shared decision-policy suite treats planning scores equal at 13 decimals
    # as ties. np.flatnonzero gives the frozen world-index order for equal values.
    world=int(max(worlds,key=lambda w:round(float(failure[w]),13)))
    return world,action


def identify(model, priority, query, policy="lazy_risk"):
    if policy!="lazy_risk":
        raise ValueError("this baseline implements lazy_risk only")
    priority=np.asarray(priority)
    if priority.shape!=(model.actions,) or not np.array_equal(np.sort(priority),np.arange(model.actions)):
        raise ValueError("priority must be a complete zero-based ranking of the action menu")
    state=model.start()
    events=[]
    while True:
        contenders=possible(state,priority)
        if not len(contenders):raise ArithmeticError("no compatible decision")
        if len(contenders)==1:
            return {"winner":int(contenders[0]),"status":"certified","events":events,"n_queries":len(events)}
        w,a=next_query(state,priority)
        response=query(w,a)
        if response is None:
            events.append([w,a,None,len(contenders)])
            return {"winner":None,"status":"abstained","contenders":contenders.tolist(),
                    "events":events,"n_queries":len(events)}
        if not isinstance(response,(bool,np.bool_)) and not (isinstance(response,(int,np.integer)) and response in (0,1)):
            raise ValueError("expected one binary simulator response or explicit refusal")
        bit=bool(response)
        events.append([w,a,int(bit),len(contenders)])
        state=state.observe(w,a,bit)[0]
        if state is None:raise ValueError("observation contradicted all hypotheses")


def worker():
    from acquisition_api import build_model
    from decision_policy import local_model
    packet=json.loads(input())
    priority=packet.pop("priority")
    scope=packet.pop("scope","joint")
    if scope not in ("joint","local"):raise ValueError("scope must be joint or local")
    model=build_model(**packet)
    if scope=="local":model=local_model(model)
    def query(w,a):
        print(json.dumps({"ask":[w,a]}),flush=True)
        return json.loads(input())
    print(json.dumps({"result":identify(model,priority,query)}),flush=True)


if __name__=="__main__":worker()
