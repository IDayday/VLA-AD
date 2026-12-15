"""Join immutable predictions to verified contact labels after both blind locks."""
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from motion_symbolic import OUT, SOURCE, TASK, digest, load, read, roster, write


def stats(cells):
    if not cells: return {}
    out=Counter(c["status"] for c in cells)
    out["targets"]=len(cells)
    for c in cells:
        out["certified"]+=int(bool(c["pred"]))
        out["safe_certified"]+=int(c["pred"]==-1)
        out["hit_certified"]+=int(c["pred"]==1)
        out["fine_certified"]+=int(bool(c["fine"]))
        out["symbolic_fine_unknown"]+=int(c["status"]=="symbolic_certificate" and c["fine"]==0)
        out["fine_exact_probe"]+=int(c["status"]=="identical_probe" and c["fine"]!=0)
        out["fine_errors"]+=int(bool(c["fine"]) and c["fine"]!=c["truth"])
        out["false_safe"]+=int(c["pred"]==-1 and c["truth"]==1)
        out["false_hit"]+=int(c["pred"]==1 and c["truth"]==-1)
        out["raw_duplicate_target"]+=int(c["rep"]!=c["a"])
    return dict(out)


def diff_ci(g):
    grouped=defaultdict(list)
    for row,x,y in g:
        grouped[row["group"]].append(x-y)
    nums=np.array([[len(v),sum(v)] for v in grouped.values()])
    ids=np.random.default_rng(20261201).integers(0,len(nums),size=(10000,len(nums)))
    sampled=nums[ids].sum(axis=1)
    return np.quantile(sampled[:,1]/sampled[:,0],[.025,.975]).tolist()


def main():
    rows=roster()
    locks={}
    for stage in ("full","active","audit","pilot"):
        locks[stage]=read(OUT/(stage+"-lock.json"))
        for ident,d in locks[stage]["cases"].items():
            assert digest(OUT/stage/(ident+".json"))==d
    actual={}
    for panel in ("blind54","crossing"):
        f,_,actions=load(panel)
        with np.load(SOURCE/panel/"verified-contacts.npz") as x:
            assert np.array_equal(f["id"],x["id"]) and actions==x["actions"].tolist()
            assert np.all(x["sat_matches_archive"])
            actual[panel]=x["actual"]
    settings=defaultdict(list)
    audit=Counter()
    coefficient_bound=0.
    smallest_margin=1e20
    max_margin_difference=0.
    outcomes=[]
    boundary=[]
    times=defaultdict(list)
    case_examples={}
    for r in rows:
        panel,i,ident=r["panel"],r["idx"],r["id"]
        data,coarse,actions=load(panel)
        full=read(OUT/"full"/(ident+".json"))
        au=read(OUT/"audit"/(ident+".json"))
        audit.update(au["verified"])
        coefficient_bound=max(coefficient_bound,au["max_scaled_coefficient_error_bound_m"])
        max_margin_difference=max(max_margin_difference,au["max_margin_difference_m"])
        if au["min_witness_margin_m"] is not None:
            smallest_margin=min(smallest_margin,au["min_witness_margin_m"])
        for t in ("solver_seconds","fine_seconds","state_seconds"):
            times[t].append(full[t])
        paths=data["paths"][i]
        for cell in full["cells"]:
            w,a=cell["w"],cell["a"]
            rep=next(j for j in range(a+1) if np.array_equal(paths[a],paths[j]))
            cell.update(truth=int(actual[panel][i,w,a]),rep=rep)
            family="VLA" if a<7 else "dense"
            for scope in ("all",family,"IL" if a in range(2,5) else "RL" if a in range(5,7) else "dense_only"):
                for group in ("pooled",panel):
                    settings[group+"/"+scope].append(cell)
                    if rep==a:
                        settings[group+"/unique_nonprobe/"+scope].append(cell)
                if r["pilot"]:
                    settings["pilot/"+scope].append(cell)
            if cell["status"]=="numerical_boundary":
                def deltas(b):
                    return np.max(np.abs(paths[a]-paths[b]),axis=0)
                distance=sorted((float(np.linalg.norm(deltas(b))),b) for b in (0,1))
                nearest=distance[0][1]
                boundary.append(dict(id=ident,w=w,a=a,nearest_probe=nearest,maximum_abs_xyyaw_delta=deltas(nearest).tolist(),
                                     witnesses=list(cell.get("witnesses",{})),checks=cell.get("checks")))
        active=read(OUT/"active"/(ident+".json"))
        terms={}
        vs=[c for c in full["cells"] if c["a"]<7]
        prior=sum(bool(c["pred"]) for c in vs)
        for name in ("geometry","signature"):
            selection=active["selection"][name]
            newly=paid=0
            if selection is not None:
                w,a=selection
                answer=int(actual[panel][i,w,a])
                cells=active["branches"][f"{w}-{a}-{answer}"]
                assert all(not c["pred"] or c["pred"]==actual[panel][i,c["w"],c["a"]] for c in cells)
                newly=sum(c["status"]=="symbolic_certificate" for c in cells)
                paid=1
            terms[name]=dict(query=selection,paid=paid,new_unqueried=newly,after=prior+paid+newly,
                             complete_cost=4+paid+10-(prior+paid+newly))
        outcomes.append(dict(**r,prior=prior,signatures=active["selection"]["signatures"],**terms))
    summaries={k:stats(v) for k,v in settings.items()}
    policy={}
    for panel in ("all","blind54","crossing"):
        rr=[r for r in outcomes if panel=="all" or r["panel"]==panel]
        d={}
        for pol in ("geometry","signature"):
            d[pol]={k:sum(r[pol][k] for r in rr) for k in ("new_unqueried","after","paid","complete_cost")}
        d.update(states=len(rr),distinct_query=sum(r["geometry"]["query"]!=r["signature"]["query"] for r in rr),
                 signature_better=sum(r["signature"]["new_unqueried"]>r["geometry"]["new_unqueried"] for r in rr),
                 geometry_better=sum(r["signature"]["new_unqueried"]<r["geometry"]["new_unqueried"] for r in rr),
                 delta_new_unqueried_per_state_CI95=diff_ci([(r,r["signature"]["new_unqueried"],r["geometry"]["new_unqueried"]) for r in rr]))
        policy[panel]=d
    for s in summaries.values():
        assert not s["false_safe"] and not s["false_hit"] and not s["fine_errors"]
    timings={k:dict(median=float(np.median(v)),max=max(v),sum=sum(v)) for k,v in times.items()}
    summary=dict(stats=summaries,active=policy, independent_audit=dict(**audit,
                 max_projection_rounding_outer_bound_m=coefficient_bound,min_verified_margin_m=smallest_margin,
                 max_decimal_double_margin_difference_m=max_margin_difference),times=timings,
                 source_hashes={panel:digest(SOURCE/panel/"verified-contacts.npz") for panel in actual},
                 blind_locks={stage:digest(OUT/(stage+"-lock.json")) for stage in locks},
                 code={f.name:digest(f) for f in sorted((TASK/"src").glob("motion_symbolic*.py"))})
    write(OUT/"summary.json",summary)
    write(OUT/"active-outcomes.json",outcomes)
    write(OUT/"numerical-boundaries.json",boundary)
    print({k:summaries[k] for k in ("pooled/VLA","pooled/all","pooled/unique_nonprobe/all")})
    print(policy)
    print(summary["independent_audit"],timings)


if __name__=="__main__":
    main()
