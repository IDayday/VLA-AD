"""Compare joint transport with scalar range search, single-world inference and direct best-first testing."""
from hashlib import sha256
import argparse
import time
import numpy as np
from feedback_data import TASK,save_json,save_arrays
from motion_clearance import geometry
from motion_evidence import ci_factory
from motion_label_transport import (SAFE,HIT,UNKNOWN,certify,geometry_states,initial_mask,representatives)
from motion_certificate_student import oracle_bank

OUT=TASK/"results/motion-query-controls"


def scalar_labels(demand,probes,truth,reps,targets,budget):
    known={(w,a):int(probes[w,a]) for a in (0,1) for w in (0,1)}
    pool=[(w,a) for a in sorted(set(reps[targets])-set((0,1))) for w in range(2)]
    paid=0
    for _ in range(budget+1):
        lower=max((demand[p] for p,y in known.items() if y==SAFE),default=-np.inf)
        upper=min((demand[p] for p,y in known.items() if y==HIT),default=np.inf)
        predicted={p:known.get(p,UNKNOWN) for p in pool}
        if lower<upper:
            for p in pool:
                if p not in known:predicted[p]=SAFE if demand[p]<=lower else HIT if demand[p]>=upper else UNKNOWN
        remaining=[p for p in pool if predicted[p]==UNKNOWN]
        if paid==budget or not remaining:break
        ordered=sorted(remaining,key=lambda p:(demand[p],p))
        query=ordered[len(ordered)//2];known[query]=int(truth[query]);paid+=1
    wrong=sum(predicted[p]!=UNKNOWN and predicted[p]!=truth[p] for p in pool)
    unsafe=sum(predicted[p]==SAFE and truth[p]==HIT for p in pool)
    return 4+paid+len(remaining),wrong,unsafe,lower>=upper


def objective_bounds(status,dist):
    hi=np.where(status==HIT,0.,dist)
    lo=np.where(status==SAFE,dist,0.)
    k=len(dist)
    if k==1:return 0,0.
    competitor=np.broadcast_to(hi,(k,k)).copy()
    np.fill_diagonal(competitor,-np.inf)
    regret=np.maximum(0.,competitor.max(1)-lo)
    best=np.lexsort((np.arange(k),-lo,-hi,regret))[0]
    return int(best),float(regret[best])


def choose_with_certificates(states,truth,probes,reps,dist,targets,policy,use_probes):
    # Only this component can call the truth oracle. All priority calculations use geometric bounds.
    ids=np.array(sorted(set(reps[targets])))
    geom=policy!="independent_bestfirst"
    alive=initial_mask(states,probes) if use_probes else np.ones(states.shape[-1],bool)
    known={(w,a):int(probes[w,a]) for a in (0,1) for w in range(2)} if use_probes else {}
    requests=0
    def status(keep,info):
        full=certify(states,keep) if geom else np.zeros(states.shape[:2],int)
        st=full[:,ids].copy()
        for j,a in enumerate(ids):
            for w in (0,1):
                if (w,a) in info:st[w,j]=info[w,a]
        return st
    def losses(st):return [objective_bounds(s,dist[ids]) for s in st]
    while True:
        st=status(alive,known);bounds=losses(st)
        if max(z[1] for z in bounds)<1e-8:break
        eligible=[(w,int(a)) for w in range(2) if bounds[w][1]>1e-8 for j,a in enumerate(ids) if st[w,j]==UNKNOWN]
        if not eligible:raise ValueError("Positive regret but no actionable uncertainty")
        if policy in ("independent_bestfirst","joint_bestfirst"):
            request=max(eligible,key=lambda p:(bounds[p[0]][1],dist[p[1]],-p[0],-p[1]))
        elif policy=="space_split":
            def split(p):
                q=states[p][alive];counts=(np.sum(q==SAFE),np.sum(q==HIT))
                return min(counts),sum(counts),dist[p[1]]
            request=max(eligible,key=split)
        elif policy=="regret_query":
            # Restrict hypotheticals to the three highest-progress unresolved candidates per world.
            shortlist=[p for w in range(2) for p in sorted((q for q in eligible if q[0]==w),
                          key=lambda q:-dist[q[1]])[:3]]
            def value(p):
                local=states[p][alive];total=max(len(local),1)
                prior_safe=(np.sum(local==SAFE)+.5*np.sum(local==UNKNOWN))/total
                after=[]
                for label in (SAFE,HIT):
                    new_alive=alive&(states[p]!=-label)
                    next_st=status(new_alive,{**known,p:label})
                    after.append(sum(v[1] for v in losses(next_st)))
                return (-(prior_safe*after[0]+(1-prior_safe)*after[1]),-max(after),dist[p[1]])
            request=max(shortlist,key=value)
        else:raise ValueError(policy)
        y=int(truth[request]);known[request]=y;requests+=1
        if geom:alive &= states[request]!=-y
        if requests>2*len(ids):raise ValueError("An oracle cell was queried twice")
    actions=np.array([ids[z[0]] for z in bounds])
    true_return=(truth[:,ids]==SAFE)*dist[ids][None,:]
    chosen=(truth[np.arange(2),actions]==SAFE)*dist[actions]
    return requests+(4 if use_probes else 0),float((true_return.max(1)-chosen).mean()),requests


def run(limit=0,panel="primary",wait=False):
    if panel=="primary":
        data,b,truth=oracle_bank()
        dest=OUT
    else:
        from motion_label_transport_extended import use_wide_grid
        from motion_certificate_student import arrays
        base=TASK/"results/motion-label-transport"/panel
        while not (base/"verified-contacts.npz").is_file():
            if not wait:raise FileNotFoundError(base/"verified-contacts.npz")
            time.sleep(15)
        use_wide_grid()
        data=arrays(base/"blind-features.npz");truth=arrays(base/"verified-contacts.npz")["actual"]
        dest=OUT/panel
    result={}
    scopes={"vla":np.arange(2,7),"all":np.arange(2,truth.shape[-1])}
    for i,(paths,v,probes) in enumerate(zip(data["paths"],data["speeds"],data["probes"],strict=True)):
        if limit and i>=limit:break
        states=geometry_states(paths,v)
        reps=representatives(paths);demand,distance=geometry(paths,v)
        coarse=np.max(paths[None,:,:,0]-v[:,None,None]*np.arange(17)[None,None,:]*.25,axis=2)
        for scope,targets in scopes.items():
            row={}
            joint=certify(states,initial_mask(states,probes))
            solo=np.zeros_like(joint);single=np.zeros_like(joint)
            for w in (0,1):
                alive=np.ones(states.shape[-1],bool)
                for a in (0,1):alive &= states[w,a]!=-probes[w,a]
                solo[w]=certify(states,alive)[w]
            for w in (0,1):
                for a in (0,1):
                    cur=certify(states,states[w,a]!=-probes[w,a])
                    contradiction=(cur!=UNKNOWN)&(single!=UNKNOWN)&(cur!=single)
                    if contradiction.any():raise ValueError("Individual probe implications disagree")
                    single=np.where(cur!=UNKNOWN,cur,single)
            for name,pred in (("joint",joint),("same_world_only",solo),("any_single_probe",single)):
                row[name+"_fraction"]=float((pred[:,targets]!=UNKNOWN).mean())
                row[name+"_wrong"]=int(((pred[:,targets]!=UNKNOWN)&(pred[:,targets]!=truth[i][:,targets])).sum())
            for name,level in (("scalar_lateral",demand),("scalar_forward",coarse)):
                for budget in (0,4):
                    cost,wrong,unsafe,contradiction=scalar_labels(level,probes,truth[i],reps,targets,budget)
                    key=f"{name}_{budget}"
                    row[key+"_complete_calls"]=cost;row[key+"_wrong"]=int(wrong);row[key+"_false_safe"]=int(unsafe)
                    row[key+"_inconsistent"]=int(contradiction)
            for name in ("independent_bestfirst","joint_bestfirst","space_split","regret_query"):
                for pre in ([False] if name=="independent_bestfirst" else [False,True]):
                    cost,lost,extra=choose_with_certificates(states,truth[i],probes,reps,distance,targets,name,pre)
                    key=name+("_with4" if pre else "_cold")
                    row[key+"_decision_calls"]=cost;row[key+"_regret_m"]=lost;row[key+"_extra_calls"]=extra
            result.setdefault(scope,[]).append(row)
        if (i+1)%25==0:print("decision and ranking controls",i+1,flush=True)
    tag="smoke" if limit else "all"
    summary={}
    for scope,rows in result.items():
        g=data["group"][:len(rows)]
        ci=ci_factory(g);metrics={k:ci([r[k] for r in rows]) for k in rows[0]}
        for k in ("joint_bestfirst","space_split","regret_query"):
            for pre in ("cold","with4"):
                a=k+"_"+pre+"_decision_calls";ref="independent_bestfirst_cold_decision_calls"
                metrics[k+"_"+pre+"_minus_independent"]=ci([r[a]-r[ref] for r in rows])
        summary[scope]={"cases":len(rows),"metrics":metrics,"total":{k:float(sum(r[k] for r in rows)) for k in rows[0]}}
    save_json(dest/(tag+"-summary.json"),summary);save_json(dest/(tag+"-rows.json"),result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--limit",type=int,default=0)
    p.add_argument("--panel",choices=("primary","blind54","crossing"),default="primary")
    p.add_argument("--wait",action="store_true");a=p.parse_args();run(a.limit,a.panel,a.wait)
