"""Condition on an explicit hidden-restart prior to quantify attainable command ambiguity."""
from collections import defaultdict
import numpy as np

from dec04_reachable_starts import own,public,OUT
from dec04_interrupted_memory import chains
from pack_labels import atomic_json
from residual_panel import read,sha


PRIORS=(0.,.01,.05,.2,.5,"uniform")


def masses(s,h):
    if h=="uniform":return np.full(s+1,1./(s+1))
    a=np.empty(s+1)
    a[0]=(1.-h)**s
    if s:a[1:]=h*(1.-h)**np.arange(s-1,-1,-1)
    if not np.isclose(a.sum(),1.,rtol=0,atol=1e-13):raise ValueError("Wrong conditional start distribution")
    return a


def group(inputs,key):
    tok,edges,base,maps,actual,plans,_,sources=inputs
    out={h:[] for h in PRIORS}
    uniform_ambiguity=set()
    for root,route in chains(len(tok),edges):
        if len(route)<3:continue
        seq=np.array([root,*edges[route,1]],int);n=len(seq)
        commands=np.full((n,n),-1,np.int32)
        for r in range(n):
            action=base[seq[r]];commands[r,r]=action
            for j in range(r+1,n):
                action=maps[route[j-1],action];commands[r,j]=action
        np.testing.assert_array_equal(commands[0],actual[seq])
        for j in range(3,n):
            s=j-3;v=commands[:s+1,j];slots=np.unique(v)
            if len(slots)==1:
                for h in PRIORS:out[h].append(0.)
                continue
            physical=plans(seq[j],slots).astype(float)
            # Group different slot IDs only when the returned physical commands coincide.
            cls=np.zeros(len(slots),int);reps=[]
            for k,plan in enumerate(physical):
                def equivalent(o):
                    difference=plan-o;yaw=difference[:,2]
                    return bool(np.linalg.norm(difference[:,:2],axis=1).max()<=1e-6 and
                                np.abs(np.arctan2(np.sin(yaw),np.cos(yaw))).max()<=1e-6)
                hits=[i for i,x in enumerate(reps) if equivalent(x)]
                if len(hits)>1:raise ValueError("Overlapping tolerance groups")
                if not hits:reps.append(plan);cls[k]=len(reps)-1
                else:cls[k]=hits[0]
            ids=cls[np.searchsorted(slots,v)]
            if len(reps)>1:uniform_ambiguity.add(str(tok[seq[j]]))
            for h in PRIORS:
                prob=np.bincount(ids,weights=masses(s,h))
                out[h].append(float(max(0,1-prob.max())))
    witness=OUT/(key+"-witnesses.json")
    if uniform_ambiguity!={v["target"] for v in read(witness)}:raise ValueError("Positive-prior ambiguity differs from geometric witnesses")
    result={}
    for h,z in out.items():
        a=np.array(z)
        if h==0. and a.max()!=0:raise ValueError("The fixed initial start should be identifiable")
        result[str(h)]={"all_windows":len(a),"mean_best_possible_error":float(a.mean()),
                       "sum_expected_mistakes":float(a.sum()),"worst_window_error":float(a.max())}
    return {"series":result,"at_least_two_physical_endpoints":len(uniform_ambiguity),"sources":sources,"witnesses":sha(witness)}


if __name__=="__main__":
    results={}
    for name in ("TUNE-confirmation","TEST"):
        for beta in ("01","04"):
            key="VLA-"+name+"-"+beta;results[key]=group(own(name,beta),key)
    results["World4Scorer"]=group(public(),"World4Scorer")
    atomic_json(OUT/"start-prior-sensitivity.json",{"status":"PASS","series":results,
       "assumptions":"Fixed observations and known full pre-window state-transition maps. Hazard h per pre-window observed edge, starts absent on the last three edges. Uniform weights possible observed startup times equally.",
       "outcome":"minimum command misclassification probability for an oracle that knows the entire unperturbed logged observation chain but not the realized random start; not an empirical service reset rate or a score regret"})
    for k,r in results.items():print(k,[(h,round(100*v["mean_best_possible_error"],4)) for h,v in r["series"].items()],flush=True)
