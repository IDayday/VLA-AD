"""Exact action identification over a union of conditionally independent local words."""
from copy import copy
import numpy as np


def priority_from_progress(progress):
    progress=np.asarray(progress,float)
    if progress.ndim!=1 or not np.isfinite(progress).all():raise ValueError("Invalid candidate progress")
    order=np.lexsort((np.arange(len(progress)),-progress))
    return np.argsort(order)


def answer(table,priority):
    risk=np.asarray(table).sum(axis=0)
    return int(np.lexsort((priority,risk))[0])


def local_model(joint):
    at=joint.start()
    model=copy(joint)
    model.weights=np.ones(1)
    mass=np.where(at.domains,np.maximum(at.marginal,np.finfo(float).tiny),0)
    model.local=(mass/mass.sum(axis=1,keepdims=True))[None]
    return model


def possible(state,priority):
    n=state.model.bits.sum(axis=1)
    support=state.local[state.alive]>0
    lo=np.where(support,n,n.max()+1).min(axis=2)
    hi=np.where(support,n,-1).max(axis=2)
    out=[]
    for a in range(len(priority)):
        required=lo[:,a,None]+(priority[None,:]<priority[a])
        out.append(bool(np.all(hi>=required,axis=1).any()))
    return np.flatnonzero(out)


def tails(counts):
    cum=np.cumsum(counts[...,::-1],axis=-1)[...,::-1]
    return np.concatenate((cum,np.zeros((*cum.shape[:-1],1))),axis=-1)


def safe_ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a),where=b>0)


def winner_mass_and_queries(state,priority):
    """Pr(winner) and Pr(bit=1,winner) for all tests, without enumerating global tables."""
    bits=state.model.bits
    worlds=bits.shape[1]
    count_index=np.eye(worlds+1)[bits.sum(axis=1)]
    weights=state.weights[state.alive]
    rows=state.local[state.alive]
    counts=rows@count_index
    count_given_one=(rows@((bits[:,:,None]*count_index[:,None,:]).reshape(len(bits),-1))).reshape(*rows.shape[:2],worlds,worlds+1)
    surv=tails(counts)
    surv_one=tails(count_given_one)
    actions=len(priority)
    costs=np.arange(worlds+1)
    mass=np.zeros(actions)
    joint=np.zeros((actions,worlds,actions))
    for winner in range(actions):
        term=weights[:,None]*counts[:,winner]
        for other in range(actions):
            if other!=winner:
                offset=int(priority[other]<priority[winner])
                term=term*surv[:,other,:][:,costs+offset]
        mass[winner]=term.sum()
        for a in range(actions):
            if a==winner:
                ratio=safe_ratio(count_given_one[:,a],counts[:,a,None,:])
            else:
                offset=int(priority[a]<priority[winner])
                ratio=safe_ratio(surv_one[:,a][:,:,costs+offset],surv[:,a,None,:][:,:,costs+offset])
            joint[a,:,winner]=np.einsum("hn,hwn->w",term,ratio)
    if not np.isclose(mass.sum(),1.,atol=2e-10):
        raise ArithmeticError("Winner masses do not partition the posterior")
    return mass,joint


def entropy_mass(prob):
    log=np.zeros_like(prob)
    np.log(prob,out=log,where=prob>0)
    return -(prob*log).sum(axis=-1)


def choose(state,priority,policy,contenders):
    unknown=state.unknown
    if policy=="ordered":
        for a in sorted(contenders,key=lambda i:priority[i]):
            w=np.flatnonzero(unknown[a])
            if len(w):return int(w[0]),int(a)
        # Logical ambiguity can live in a source even if it cannot win.
        a,w=np.argwhere(unknown)[0]
        return int(w),int(a)
    if policy=="gbs":return state.select("gbs")
    mass,q1=winner_mass_and_queries(state,priority)
    q1=np.clip(q1,0,mass[None,None,:])
    q0=mass-q1
    p1=q1.sum(axis=-1)
    p0=q0.sum(axis=-1)
    if policy=="information":
        score=entropy_mass(mass)-entropy_mass(q1)-entropy_mass(q0)+entropy_mass(np.stack((p1,p0),axis=-1))
    elif policy=="class_edge":
        score=-(p1*(p1**2-(q1**2).sum(axis=-1))+p0*(p0**2-(q0**2).sum(axis=-1)))
    else:
        raise ValueError("Unknown decision-identification policy")
    # Quantities agreeing to double-precision rounding have the same information value.
    vals=[(round(float(score[a,w]),13),round(float(p0[a,w]*p1[a,w]),13),-int(priority[a]),-int(w),int(a))
          for a,w in np.argwhere(unknown)]
    _,_,_,minus_w,a=max(vals)
    return -minus_w,a


def identify(model,priority,query,policy):
    state=model.start()
    events=[]
    while True:
        contenders=possible(state,priority)
        if len(contenders)==1:break
        if not len(contenders):raise ArithmeticError("No compatible decision")
        w,a=choose(state,priority,policy,contenders)
        response=query(w,a)
        if response is None:
            events.append([w,a,None,len(contenders)])
            return {"winner":None,"status":"abstained","contenders":contenders.tolist(),"events":events,"n_queries":len(events)}
        if not isinstance(response,(bool,np.bool_)) and not (isinstance(response,(int,np.integer)) and response in (0,1)):
            raise ValueError("Expected a single binary simulator response or an explicit refusal")
        bit=bool(response)
        events.append([w,a,int(bit),len(contenders)])
        state=state.observe(w,a,bit)[0]
        if state is None:raise ValueError("Observation contradicted all hypotheses")
    return {"winner":int(contenders[0]),"status":"certified","events":events,"n_queries":len(events)}
