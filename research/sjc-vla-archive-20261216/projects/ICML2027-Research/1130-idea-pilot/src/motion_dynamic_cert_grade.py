"""Grade frozen initial certificates and replay sequential purchases with a query-only callback."""

from hashlib import sha256
from time import perf_counter,process_time
import numpy as np

from motion_dynamic_cert import choose_model,feasible,own_masks,read_state,cache_path
from motion_dynamic_cert_io import OUT,OLD,KINDS,TEACHERS,read,write,load,digest,arrays


def interval(groups):
    g,inv=np.unique(groups,return_inverse=True);n=len(g)
    weight=np.random.default_rng(203119).multinomial(n,np.full(n,1/n),size=5000)
    den=weight@np.bincount(inv)
    def calc(x):
        vals=np.asarray(x,dtype=float)
        draws=(weight@np.bincount(inv,weights=vals))/den
        return [float(vals.mean()),*np.quantile(draws,[.025,.975]).tolist()]
    return calc


def stats(p,z,empty,ci):
    good=p<0;hit=p>0;known=good|hit
    return {"certified":int(known.sum()),"total":p.size,"coverage_pp":ci(known.mean((1,2))*100),
            "unknown":int((p==0).sum()),"safe":int(good.sum()),"contact":int(hit.sum()),
            "dangerous_false_safe":int((good&(z>0)).sum()),"false_contact":int((hit&(z<0)).sum()),
            "empty_one_or_both_worlds_cases":int(empty.sum()),
            "wrong_case_count":int(np.any((p!=0)&(p!=z),axis=(1,2)).sum())}


def metrics(data,truth,pred):
    group=data["group"];ci=interval(group)
    out={}
    for r,name in enumerate(KINDS):
        modes={}
        comparisons={}
        for tag,scope in (("native",slice(2,7)),("il",slice(2,5)),("rl",slice(5,7)),("dense",slice(7,None)),("all",slice(2,None))):
            pp=pred["prediction"][:,r,:,:,scope];tt=truth["contact"][:,r,:,scope]
            modes[tag]={k:stats(pp[:,m],tt,np.any(pred["world_compatible_boxes"][:,r,m]==0,axis=1),ci) for m,k in enumerate(TEACHERS)}
            comparisons[tag]={}
            for j,k in ((1,2),(2,3),(0,2)):
                diff=(pp[:,j]!=0).astype(float)-(pp[:,k]!=0).astype(float)
                comparisons[tag][TEACHERS[j]+"_minus_"+TEACHERS[k]+"_coverage_pp"]=ci(100*diff.mean((1,2)))
        out[name]={"scopes":modes,"paired_differences":comparisons}
    return out


def representative(paths):
    mapping={};inds=[]
    for i,p in enumerate(paths):
        key=np.ascontiguousarray(np.where(p==0.,0.,p)).tobytes()
        inds.append(mapping.setdefault(key,i))
    return np.asarray(inds)


def case_queries(state,observed,case_id,mode,scope_end,policy,rep,oracle):
    # A single callback discloses exactly one world/action label to this simulation.
    sub=choose_model(state,mode)
    own=own_masks(sub,observed)
    asked={(w,j):int(observed[w,j]) for w in range(2) for j in range(2)}
    initial_targets=sorted({(w,int(rep[j])) for j in range(2,scope_end) for w in range(2)},key=lambda q:(q[1],q[0]))
    entries=[q for q in initial_targets if q not in asked]
    fixed={q:i for i,q in enumerate(entries)}
    random={q:sha256(f"dynamic-cert-order-v1/{case_id}/{scope_end}/{q[0]}/{q[1]}".encode()).digest() for q in entries}
    previously={}
    trace=[]; snapshots={}
    for b in range(5):
        live=feasible(own,mode)
        inferred={};splits={}
        for w in range(2):
            actions=[q[1] for q in entries if q[0]==w and q not in asked]
            if not actions:continue
            avail=live[w].ravel()
            if not avail.any():
                for j in actions:splits[w,j]=(0,0)
                continue
            if mode=="C_independent_a":
                # Number of allowed partner acceleration boxes per shared geometry.
                weights=np.broadcast_to(live[1-w].sum(0),live[w].shape).ravel()[avail].astype(np.int32)
            else:weights=None
            # Loop by candidate to keep the temporary arrays bounded for a wide support.
            for j in actions:
                if (w,j) in previously:
                    inferred[w,j]=previously[w,j];continue
                states=sub[w,j].ravel()[avail]
                if states.max()<0:inferred[w,j]=-1;continue
                if states.min()>0:inferred[w,j]=1;continue
                if policy=="maximum_split":
                    if weights is None:ns=int((states<0).sum());nh=int((states>0).sum())
                    else:ns=int(weights[states<0].sum());nh=int(weights[states>0].sum())
                    splits[w,j]=(min(ns,nh),ns+nh)
                else:splits[w,j]=(0,0)
        previously=inferred
        remaining=sorted(splits,key=fixed.__getitem__)
        if b==0 or b==4 or not remaining:
            # Fallback cost counts actual unresolved unique calls after purchased prefix, inclusive.
            snapshots[b]={"actual_queries":len(trace),"unique_unresolved":len(remaining),
                          "calls_including_4_probes":4+len(trace)+len(remaining),
                          "naive_unique_including_probes":4+len(entries),"unique_certificate":len(inferred)}
        if b==4 or not remaining:break
        if policy=="maximum_split":
            selected=max(remaining,key=lambda q:(*splits[q],-fixed[q]))
        elif policy=="random_order":selected=min(remaining,key=random.__getitem__)
        else:selected=remaining[0]
        w,j=selected
        value=int(oracle(w,j))
        if value not in (-1,1):raise ValueError("Invalid oracle answer")
        trace.append([w,j,value]);asked[w,j]=value;own[w]&=sub[w,j]!=-value
    for q in remaining:
        asked[q]=int(oracle(*q))
    final={**inferred,**asked}
    filled=np.array([[final[w,int(rep[j])] for j in range(2,scope_end)] for w in range(2)])
    if 4 not in snapshots:snapshots[4]=snapshots[b]
    return filled,trace,snapshots


def grade():
    lock=read(OUT/"blind-lock.json")
    if digest(OUT/"blind-predictions.npz")!=lock["predictions_sha256"]:raise ValueError("Blind output changed")
    for file,h in lock["allowed_source_sha256"].items():assert digest(OUT/file)==h
    raw=load(OUT/"public-paths.npz");p=load(OUT/"blind-predictions.npz");z=load(OUT/"private-truth.npz")
    assert np.array_equal(p["id"],raw["id"]) and np.array_equal(p["id"],z["id"])
    with np.load(OLD/"blind-predictions.npz") as old:
        if not np.array_equal(old["prediction"],p["prediction"][:,2,0]):raise ValueError("Stationary acceleration regression failed")
    outcomes=metrics(raw,z,p)
    write(OUT/"initial-summary.json",outcomes)
    rows=[];mismatch=0;start=perf_counter();cpu=process_time()
    for i,ident in enumerate(raw["id"]):
        if digest(cache_path(ident))!=lock["state_hashes"][str(ident)]:raise ValueError("Certificate cache drift")
        state=read_state(ident)
        reps=representative(raw["paths"][i])
        for r,m in ((0,1),(1,2)):
            mode=TEACHERS[m];observed=z["contact"][i,r,:,:2]
            for scope,end in (("native",7),("all",28)):
                for policy in ("maximum_split","fixed_order","random_order"):
                    calls=[]
                    def get(w,j):
                        calls.append([w,j]);return z["contact"][i,r,w,j]
                    filled,trace,snaps=case_queries(state,observed,str(ident),mode,end,policy,reps,get)
                    truth=z["contact"][i,r,:,2:end]
                    bad=int((filled!=truth).sum());mismatch+=bad
                    if 4+len(calls)!=snaps[4]["calls_including_4_probes"] or len(set(map(tuple,calls)))!=len(calls):
                        raise ValueError("Query budget does not match realized oracle accesses")
                    rows.append({"id":ident,"group":raw["group"][i],"regime":KINDS[r],"teacher":mode,"scope":scope,
                                 "policy":policy,"priority_trace":trace,"verifier_mismatches":bad,
                                 "cost_0":snaps[0],"cost_4":snaps[4],"query_and_fallback_calls":calls})
        if (i+1)%9==0:print("replayed",i+1,flush=True)
    timing={"wall_s":perf_counter()-start,"cpu_s":process_time()-cpu}
    if mismatch:raise ValueError(f"Incorrect full target labels in valid teacher: {mismatch}")
    write(OUT/"query-traces.json",{"rows":rows,"timing":timing})
    results={}
    for regime in KINDS[:2]:
        results[regime]={}
        for scope in ("native","all"):
            grid={};base=None;ci=interval(raw["group"])
            for policy in ("maximum_split","fixed_order","random_order"):
                sel=[x for x in rows if x["regime"]==regime and x["scope"]==scope and x["policy"]==policy]
                assert [x["id"] for x in sel]==list(raw["id"])
                grid[policy]=np.array([x["cost_4"]["calls_including_4_probes"] for x in sel])
                if base is None:base=np.array([x["cost_0"]["calls_including_4_probes"] for x in sel])
            case=results[regime][scope]={k:ci(v) for k,v in grid.items()}
            case["no_priority"]=ci(base)
            case["naive_unique_exhaustive"]=ci([x["cost_4"]["naive_unique_including_probes"] for x in sel])
            case["active_minus_fixed"]=ci(grid["maximum_split"]-grid["fixed_order"])
            case["active_minus_random"]=ci(grid["maximum_split"]-grid["random_order"])
    write(OUT/"query-summary.json",{"costs":results,"wall_cpu_s":timing,"full_truth_mismatches":mismatch})


if __name__=="__main__":grade()
