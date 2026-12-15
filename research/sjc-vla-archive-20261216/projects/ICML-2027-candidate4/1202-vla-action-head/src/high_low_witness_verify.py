"""Independently replay saved box witnesses and aggregate complete TRAIN64 groups."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from time import monotonic

import numpy as np

from high_low_witness_data import (BAND, CATEGORIES, CONTRACT_SHA256, DEGENERATE, FULL, GAP, GUARD, NO,
                                  PROTOCOLS, TASK, TOL, UNKNOWN, YES, box, group_root, load_group,
                                  proof_rows, put, read, sha)


LD = np.longdouble
CHECK = GUARD/4


def as_ld(x):
    return np.asarray(x,dtype=LD)


def verify_close(observed, recorded):
    if not np.isfinite(recorded) or abs(observed-recorded)>CHECK:
        raise ArithmeticError(f"Saved scalar {recorded} disagrees with independent replay {observed}")


def classify(lo,hi):
    if float(lo)>TOL:
        return YES
    return NO if float(hi)<=TOL else UNKNOWN


def replay_edges(points,scores):
    i,j = np.triu_indices(len(scores),1)
    a,b = scores[i],scores[j]
    keep = (abs(a-b)>=GAP)&(np.maximum(a,b)>=scores.max()-BAND)
    better=np.where(a>=b,i,j)[keep]
    worse=np.where(a>=b,j,i)[keep]
    # The original degeneracy cutoff uses the original FP64 norm.
    keep=np.linalg.norm(points[better]-points[worse],axis=-1)>DEGENERATE
    removed = int((~keep).sum())
    better,worse=better[keep],worse[keep]
    high,low=as_ld(points[better]),as_ld(points[worse])
    displacement=high-low
    norm=np.sqrt(np.sum(displacement*displacement,axis=-1))
    normal=displacement/norm[:,None]
    intercept=np.sum(normal*(high+low)/2,axis=-1)
    return normal,intercept,better,worse,removed


def centered(h,b,lo,hi):
    center=(hi+lo)/2
    return b-h @ center,(hi-lo)/2


def one_edge(h,b,lo,hi):
    shifted,radius=centered(h,b,lo,hi)
    return shifted-np.sum(np.abs(h)*radius,axis=-1)


def checked_weights(weights,n):
    lam=as_ld(weights)
    if (lam.shape!=(n,) or not np.isfinite(lam).all() or np.any(lam<0) or abs(lam.sum()-1)>1e-12):
        raise ArithmeticError("Dual weights fail normalization or nonnegativity")
    return lam/lam.sum()


def checked_bound(h,b,weights,lo,hi):
    lam=checked_weights(weights,len(b))
    intercept,radius=centered(h,b,lo,hi)
    return np.sum(lam*intercept)-np.sum(np.abs(lam @ h)*radius)


def verify_certificate(cert,h,b,lo,hi):
    z=as_ld(cert["point"])
    if z.shape!=lo.shape or not np.isfinite(z).all() or (z<lo).any() or (z>hi).any():
        raise ArithmeticError("A stored primal point is outside the immutable box")
    raw_upper=(b-h@z).max() if len(b) else LD(0)
    weights=cert["dual_weights"]
    if weights is None:
        raw_lower=one_edge(h,b,lo,hi).max() if len(b) else LD(0)
    else:
        raw_lower=checked_bound(h,b,weights,lo,hi)
    for observed,key in ((raw_upper,"upper_raw"),(raw_upper+GUARD,"upper_bound"),
                         (raw_lower,"lower_raw"),(raw_lower-GUARD,"lower_bound")):
        verify_close(observed,cert[key])
    label=classify(raw_lower-GUARD,raw_upper+GUARD)
    if label!=cert["state"] or raw_lower-GUARD>raw_upper+GUARD:
        raise ArithmeticError("A stored interval or verdict does not follow from its witnesses")
    return label


def independent_pair_maxima(h,b,lo,hi):
    """Independent long-double box support replay at all actual roots."""
    left,right=np.triu_indices(len(b),1)
    intercept,radius=centered(h,b,lo,hi)
    values=np.empty(len(left),dtype=LD)
    for begin in range(0,len(left),128):
        sl=slice(begin,begin+128)
        i,j=left[sl],right[sl]
        a,c=h[i],h[j]
        denom=c-a
        roots=np.divide(c,denom,out=np.zeros_like(c),where=denom!=0)
        roots=np.where((roots>0)&(roots<1),roots,0)
        all_roots=np.concatenate((np.full((len(a),1),0,dtype=LD),
                                  np.full((len(a),1),1,dtype=LD),roots),axis=1)
        candidates=c[:,None]+all_roots[:,:,None]*(a-c)[:,None]
        largest=np.abs(candidates)@radius
        linear=intercept[j,None]+all_roots*(intercept[i]-intercept[j])[:,None]
        values[sl]=(linear-largest).max(axis=1)
    return left,right,values


def verify_pair(best,h,b,lo,hi,expected_max):
    actual=checked_bound(h,b,best["weights"],lo,hi)
    for observed,key in ((actual,"lower_raw"),(actual-GUARD,"lower_bound"),
                         (expected_max,"maximizing_value"),(expected_max+GUARD,"upper_bound")):
        verify_close(observed,best[key])
    if abs(actual-expected_max)>CHECK or best["state"]!=classify(actual-GUARD,expected_max+GUARD):
        raise ArithmeticError("The archived weights are not the replayed two-edge maximum")
    if "primal" in best:
        verify_certificate(best["primal"],h,b,lo,hi)
    return abs(actual-as_ld(best["lower_raw"]))


def checked_star(star,h,b,high,lo,hi):
    if star["high_positions"]!=high.tolist():
        raise ArithmeticError("A common-low star changed its complete high action set")
    state=verify_certificate(star["certificate"],h,b,lo,hi)
    single=star["single"]
    scores=one_edge(h,b,lo,hi)
    strongest=high.tolist().index(single["high_position"])
    raw=scores.max()
    verify_close(raw,scores[strongest])
    verify_close(raw,single["value"])
    verify_close(raw-GUARD,single["lower_bound"])
    verify_close(raw+GUARD,single["upper_bound"])
    if single["state"]!=classify(raw-GUARD,raw+GUARD):
        raise ArithmeticError("Changed single-edge verdict")
    total=len(b)*(len(b)-1)//2
    pairs=star["pairs"]
    if state==NO or total==0:
        result={"total":total,"checked":0,"implied_by_star_primal":total,"infeasible":0,
                "feasible":total,"unresolved":0,"best":None}
        if pairs!=result:
            raise ArithmeticError("A pruned pair has no valid full-star primal")
        return None
    left,right,values=independent_pair_maxima(h,b,lo,hi)
    pos=int(np.count_nonzero(values-GUARD>TOL))
    neg=int(np.count_nonzero(values+GUARD<=TOL))
    expected=(total,total,0,pos,neg,total-pos-neg)
    if tuple(pairs[k] for k in ("total","checked","implied_by_star_primal","infeasible","feasible","unresolved"))!=expected:
        raise ArithmeticError("The complete within-star pair enumeration disagrees")
    new=pairs["best"]
    i,j=map(high.tolist().index,new["high_positions"])
    if not 0<=i<j<len(high):
        raise ArithmeticError("The archived pair is not a distinct ordered two-edge subset")
    selected=(left==i)&(right==j)
    if selected.sum()!=1:
        raise ArithmeticError("The archived pair has invalid edge positions")
    largest=values.max()
    verify_close(values[selected][0],largest)
    verify_pair(new,h[[i,j]],b[[i,j]],lo,hi,largest)
    return largest


def category(stars,global_state):
    ordered=((any(x["single"]["state"]==YES for x in stars),"single_edge"),
             (any(x["single"]["state"]==UNKNOWN for x in stars),"unresolved"),
             (any(x["pairs"]["infeasible"] for x in stars),"two_same_low"),
             (any(x["pairs"]["unresolved"] for x in stars),"unresolved"),
             (any(x["certificate"]["state"]==YES for x in stars),"three_or_more_same_low"),
             (any(x["certificate"]["state"]==UNKNOWN for x in stars),"unresolved"),
             (global_state==YES,"multiple_lows"),
             (global_state==NO,"global_feasible_at_tolerance"))
    return next((label for cond,label in ordered if cond),"unresolved")


def verify_outcome(result,h,b,better,worse,lo,hi):
    state=verify_certificate(result["global_certificate"],h,b,lo,hi)
    stars=result["stars"]
    if [s["low_position"] for s in stars]!=np.unique(worse).tolist():
        raise ArithmeticError("The collective contains missing or duplicated common-low stars")
    maxima=[]
    for star in stars:
        selection=worse==star["low_position"]
        new=checked_star(star,h[selection],b[selection],better[selection],lo,hi)
        if new is not None:
            maxima.append(new)
    strongest=result["strongest_pair"]
    strongest_replay_error=None
    if bool(maxima)!=(strongest is not None):
        raise ArithmeticError("Missing reported maximum over fully enumerated stars")
    if strongest is not None:
        other=strongest["low_position"]
        indices=np.flatnonzero(worse==other)
        edge_list=better[indices].tolist()
        j,k=map(edge_list.index,strongest["high_positions"])
        identity=indices[[j,k]]
        strongest_replay_error=float(verify_pair(strongest,h[identity],b[identity],lo,hi,max(maxima)))
    inferred=category(stars,state)
    if inferred!=result["minimum_category"]:
        raise ArithmeticError("Smallest witness category is not implied by the checked certificate family")
    if state==NO and any(s["certificate"]["state"]!=NO for s in stars):
        raise ArithmeticError("The global primal does not account for the smaller subsets")
    if inferred in ("single_edge","two_same_low","three_or_more_same_low") and state==NO:
        raise ArithmeticError("A positive local witness contradicts the claimed global primal")
    return inferred,strongest_replay_error


def actions_identity(job,p):
    indices=[p["low_position"],*p["high_positions"]]
    for role,i in zip(("low","high_1","high_2"),indices,strict=True):
        row=p["actions"][role]
        expected=(i,int(job["order"][i]),int(job["ids"][i]))
        if (row["menu_position"],row["original_slot"],row["bank_id"])!=expected:
            raise ArithmeticError("Action identity changed in the plot record")
        if (not np.array_equal(row["pose_ego_8x3"],job["poses"][i]) or not np.array_equal(row["phi"],job["points"][i])
                or row["native_return"]!={v:float(job["scores"][v][i]) for v in PROTOCOLS}):
            raise ArithmeticError("The saved plot trajectory, coordinates or native returns changed")


def verified_scene(payload):
    job,row=payload
    if any(row[k]!=job[k] for k in ("row","token","session","pair_id")) or set(row["protocols"])!=set(PROTOCOLS):
        raise ArithmeticError("TRAIN scene identity changed")
    lo,hi=map(as_ld,box())
    measurements={}
    for v,outcome in row["protocols"].items():
        h,b,better,worse,removed=replay_edges(job["points"],job["scores"][v])
        history=job["historical"][v]
        fields=dict(edge_count=history["edges"],slack=history["slack"],dual_lower=history["dual_lower"],certified=history["certified"])
        if any(outcome["historical"][k]!=value for k,value in fields.items()) or outcome["edge_count"]!=len(b) or outcome["discarded_degenerate_edges"]!=removed:
            raise ArithmeticError("The stored edge population or original full top result changed")
        slack=outcome["global_certificate"]["solver_slack"] if len(b) else 0.
        expected=slack-history["slack"]
        verify_close(expected,outcome["historical"]["fresh_slack_delta"])
        if abs(expected)>2e-6:
            raise ArithmeticError("The independently loaded historical top optimum disagrees")
        value,replay_error=verify_outcome(outcome,h,b,better,worse,lo,hi)
        best=outcome["strongest_pair"]
        if best is not None:
            actions_identity(job,best)
        stars=outcome["stars"]
        measurements[v]=dict(minimum_category=value,global_state=outcome["global_certificate"]["state"],
                             historical_certified=history["certified"],has_top_edges=bool(len(b)),
                             stars_count=len(stars),stars_infeasible=sum(x["certificate"]["state"]==YES for x in stars),
                             stars_feasible=sum(x["certificate"]["state"]==NO for x in stars),
                             stars_unresolved=sum(x["certificate"]["state"]==UNKNOWN for x in stars),
                             strongest_positive_pair=(best is not None and best["state"]==YES),
                             strongest_pair_lower=best["lower_bound"] if best else None,
                             strongest_pair_independent_abs_error=replay_error,
                             **{f"pairs_{k}":sum(star["pairs"][k] for star in stars)
                                for k in ("total","checked","implied_by_star_primal","feasible","infeasible","unresolved")})
    return {**{k:row[k] for k in ("row","token","session","pair_id")},"protocols":measurements}


def force_real_pairs(jobs):
    from high_low_witness import pair_maxima
    from preference_feasibility import constraints

    start=monotonic()
    lo,hi=box()
    checked,worst=0,0.
    for job in jobs:
        for scores in job["scores"].values():
            h,b,_,low_id=constraints(job["points"],scores,GAP,True,0.)
            hh,bb,_,same,discarded=replay_edges(job["points"],scores)
            if not np.array_equal(low_id,same):
                raise ArithmeticError("Independent real source pair positions changed")
            for low in np.unique(low_id):
                select=low_id==low
                ai,aj,x,_=pair_maxima(h[select],b[select],lo,hi)
                ci,cj,y=independent_pair_maxima(hh[select],bb[select],*map(as_ld,(lo,hi)))
                if not np.array_equal(ai,ci) or not np.array_equal(aj,cj):
                    raise ArithmeticError("The two real enumeration implementations disagree on membership")
                worst=max(worst,float(np.max(abs(x-y),initial=0)))
                checked+=len(x)
    if worst>CHECK:
        raise ArithmeticError("Forced comparison on real pairs exceeded the replay tolerance")
    return dict(real_pairs=checked,max_abs_float64_vs_longdouble=worst,wall_s=monotonic()-start)


def verify_group(args):
    start=monotonic()
    smoke=args.mode=="smoke"
    jobs,expected=load_group(args.group,args.groups,smoke)
    root=group_root(args.group,args.groups,smoke)
    receipt=read(root/"solved.json")
    path=root/"witnesses.jsonl.gz"
    if (receipt["status"]!="SOLVED_PENDING_INDEPENDENT_REPLAY" or receipt["provenance"]!=expected
            or receipt["witnesses_sha256"]!=sha(path) or receipt["rows"]!=len(jobs)):
        raise ValueError("Witness evidence or its frozen input provenance changed")
    data=zip(jobs,proof_rows(path),strict=True)
    if args.workers==1:
        rows=list(map(verified_scene,data))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows=list(pool.map(verified_scene,data,chunksize=2))
    forced=force_real_pairs(jobs) if smoke else None
    record=dict(status="VERIFIED_TRAIN_ONLY",contract_sha256=CONTRACT_SHA256,provenance=expected,
                solved_sha256=sha(root/"solved.json"),witnesses_sha256=sha(path),rows=rows,
                forced_real_pair_gate=forced,
                longdouble_mantissa_bits=int(np.finfo(LD).nmant+1),elapsed_s=monotonic()-start)
    put(root/"verified.json",record)
    print(f"Replayed {len(rows)} TRAIN rows and both protocols in {record['elapsed_s']:.3f}s",flush=True)


def bootstrap(mask,groups,picks,denom=None):
    counted=np.bincount(groups,weights=mask,minlength=picks.shape[1])
    norm=np.bincount(groups,weights=denom,minlength=picks.shape[1]) if denom is not None else np.bincount(groups)
    d=norm[picks].sum(axis=1)
    draws=counted[picks].sum(axis=1)
    draws=draws[d>0]/d[d>0]
    n=int(norm.sum())
    return {"numerator":int(counted.sum()),"denominator":n,"fraction":float(counted.sum()/n) if n else None,
            "recording_bootstrap_ci95":np.quantile(draws,[.025,.975]).tolist() if len(draws) else None}


def merge(args):
    jobs,complete=load_group()
    roots=[group_root(i,args.groups) for i in range(args.groups)]
    rows,files=[],{}
    for group,path in enumerate(roots):
        marker=path/"verified.json"
        r=read(marker)
        prov=r["provenance"]
        if (r["status"]!="VERIFIED_TRAIN_ONLY" or r["contract_sha256"]!=CONTRACT_SHA256
                or (prov["mode"],prov["group"],prov["groups"])!=("full",group,args.groups)
                or prov["source_sha256"]!=complete["source_sha256"] or prov["design"]!=complete["design"]
                or r["solved_sha256"]!=sha(path/"solved.json") or r["witnesses_sha256"]!=sha(path/"witnesses.jsonl.gz")
                or sorted(x["row"] for x in r["rows"])!=prov["rows"]):
            raise ValueError("Incomplete or changed independently verified shard")
        expected_pairs=complete["pair_ids"][group::args.groups]
        if sorted({x["pair_id"] for x in r["rows"]})!=expected_pairs or prov["pair_ids"]!=expected_pairs:
            raise ValueError("Missing registered scene pair in group")
        rows.extend(r["rows"])
        files[str(path.relative_to(TASK))]=sha(marker)
    rows.sort(key=lambda r:r["row"])
    identity=lambda r:tuple(r[k] for k in ("row","token","session","pair_id"))
    if [identity(r) for r in rows]!=[identity(j) for j in jobs] or len(rows)!=2048:
        raise ValueError("Aggregate does not exactly cover registered TRAIN64")
    logs,idx=np.unique([r["session"] for r in rows],return_inverse=True)
    rng=np.random.default_rng(270481)
    picks=rng.integers(len(logs),size=(5000,len(logs)))
    versions={}
    for v in PROTOCOLS:
        output=[r["protocols"][v] for r in rows]
        counts=[x["minimum_category"] for x in output]
        history=np.array([x["historical_certified"] for x in output],dtype=bool)
        global_yes=np.array([x["global_state"]==YES for x in output],dtype=bool)
        full_confusion=Counter(f"{int(x['historical_certified'])}:{x['global_state']}" for x in output)
        min_group={}
        for c in CATEGORIES:
            mask=np.equal(counts,c)
            min_group[c]={"all":bootstrap(mask,idx,picks),
                          "within_original_lp_certified":bootstrap(mask & history,idx,picks,history)}
        indicator=lambda key:np.array([x[key] for x in output],dtype=bool)
        versions[v]=dict(minimum_category=min_group,
                         any_two_edge_witness=bootstrap(indicator("strongest_positive_pair"),idx,picks),
                         any_same_low_witness=bootstrap(np.array([x["stars_infeasible"]>0 for x in output]),idx,picks),
                         original_full_top=bootstrap(history,idx,picks),
                         current_full_top=bootstrap(global_yes,idx,picks),
                         original_certified_vs_current_state=dict(full_confusion),
                         examined_scenes_having_edges=int(indicator("has_top_edges").sum()),
                         pair_and_star_coverage={k:sum(x[k] for x in output) for k in output[0]
                                                 if k.startswith(("pairs_","stars_"))},
                         positive_pairs_with_figure_identity_available=
                         [r["token"] for r,x in zip(rows,output,strict=True) if x["strongest_positive_pair"]])
    result=dict(status="COMPLETE_INDEPENDENTLY_VERIFIED_TRAIN_ONLY",contract_sha256=CONTRACT_SHA256,
                scenes=len(rows),source_recordings=len(logs),bootstrap_draws=len(picks),bootstrap_seed=270481,
                groups=files,design=complete["design"],versions=versions)
    out=FULL/f"groups-{args.groups:02d}"
    put(out/"summary.json",result)
    print(f"Verified 2,048 TRAIN scene identities and published {out/'summary.json'}",flush=True)


def synthetic():
    from scipy.optimize import linprog
    from high_low_witness import decompose
    from preference_feasibility import constraints

    def outside_hull(high, low):
        normal=high-low
        # Strict separation and feasibility after rescaling are equivalent to low outside the convex hull.
        n,d=normal.shape
        primal=linprog(np.zeros(n),A_eq=np.vstack((normal.T,np.ones(n))),
                       b_eq=np.r_[np.zeros(d),1.],bounds=[(0.,None)]*n,method="highs")
        return not primal.success

    fixtures=[
        ("two_highs_and_preferred_nearest_is_possible",[[-1.],[1.],[5.],[0.]],[1,1,1,0],[-10.],[10.],"two_same_low"),
        ("one_sided",[[-1.],[1.],[5.]],[0,1,1],[-10.],[10.],"global_feasible_at_tolerance"),
        ("active_box_boundary",[[0.],[1.]],[0,1],[-2.],[.5],"global_feasible_at_tolerance"),
        ("duplicate_high_low_and_tied_high",[[0.],[0.],[1.],[1.]],[0,1,1,1],[-2.],[4.],"global_feasible_at_tolerance"),
        ("requires_three_high",[[1.,0.],[-.5,np.sqrt(3.)/2],[-.5,-np.sqrt(3.)/2],[0.,0.]],[1,1,1,0],
         [-10.,-10.],[10.,10.],"three_or_more_same_low"),
        ("requires_two_lows",[[-1.,0.],[1.,0.],[0.,.1],[0.,-.1]],[1,1,0,0],[-10.,-10.],[10.,10.],"multiple_lows"),
        ("one_edge_outside_box",[[0.],[10.]],[0,1],[-1.],[4.],"single_edge"),
        ("no_edges",[[0.],[1.]],[1,1],[-1.],[1.],"global_feasible_at_tolerance")]
    outcomes={}
    for name,p,q,l,u,expected in fixtures:
        p,q,l,u=map(lambda x:np.asarray(x,dtype=np.float64),(p,q,l,u))
        h,b,a,c=constraints(p,q,GAP,True,0.)
        result=decompose(h,b,a,c,l,u,p)
        hh,bb,aa,cc,removed=replay_edges(p,q)
        observed,_=verify_outcome(result,hh,bb,aa,cc,*map(as_ld,(l,u)))
        assert observed==expected,(name,observed)
        outcomes[name]=dict(category=observed,edges=len(b),degenerate_edges_removed=removed,
                            global_certified_lower=result["global_certificate"]["lower_bound"],
                            global_primal_upper=result["global_certificate"]["upper_bound"])
        if name=="two_highs_and_preferred_nearest_is_possible":
            star=result["stars"][0]
            out=star["pairs"]
            assert out["infeasible"]==2 and q[np.argmin(np.linalg.norm(p-np.array([5.]),axis=1))]==1
            assert not outside_hull(p[:3],p[3]) and outside_hull(p[1:3],p[3])
            wrong=deepcopy(result)
            wrong["strongest_pair"]["weights"]=[1.1,-.1]
            bad=deepcopy(result)
            bad["global_certificate"]["point"]=[100.]
            for forged in (wrong,bad):
                try:
                    verify_outcome(forged,hh,bb,aa,cc,*map(as_ld,(l,u)))
                except ArithmeticError:
                    continue
                raise AssertionError("The verifier admitted a corrupted certificate")
            outcomes[name].update(high_hull_contains_low=True,one_sided_high_hull_contains_low=False,
                                  at_z5_nearest_native_return=1.,tampered_negative_lambda_rejected=True,
                                  tampered_out_of_box_primal_rejected=True)
    from high_low_witness import optimize
    h,b,l,u=map(lambda x:np.asarray(x,dtype=np.float64),([[1.]],[TOL],[-1.],[0.]))
    exact_boundary=optimize(h,b,l,u)
    assert verify_certificate(exact_boundary,*map(as_ld,(h,b,l,u)))==UNKNOWN
    outcomes["guarded_threshold"]=exact_boundary["state"]
    boundary=np.float64(.20)-.05
    p=np.array([[0.],[1.],[2.],[3.]])
    q=np.array([.20,boundary,np.nextafter(boundary,0.),0.])
    _,_,hi,lo,_=replay_edges(p,q)
    assert list(zip(hi,lo))==[(0,3),(1,3)]
    for distance,count in ((DEGENERATE,0),(np.nextafter(DEGENERATE,np.inf),1)):
        for gap,edge_count in ((GAP,count),(np.nextafter(GAP,0),0)):
            p=np.array([[0.],[distance]])
            q=np.array([0.,gap])
            a=constraints(p,q,GAP,True,0.)
            independent=replay_edges(p,q)
            assert len(a[1])==len(independent[1])==edge_count
    outcomes["native_selection_thresholds_binary64_edges_ok"]=True
    put(TASK/"records/high-low-witness-synthetic.json",dict(status="PASS",fixtures=outcomes,contract_sha256=CONTRACT_SHA256,
                                                          guard=GUARD,tolerance=TOL))
    print("Analytic, exact ties and bounds, degeneracy and corruption gates passed",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("synthetic","smoke","verify","merge"))
    parser.add_argument("--group",type=int,default=0)
    parser.add_argument("--groups",type=int,default=4)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    if args.mode=="smoke":
        args.group,args.groups=0,1
    if not 0<=args.group<args.groups<=32 or not 1<=args.workers<=32:
        parser.error("Invalid fixed group or worker count")
    if np.finfo(LD).nmant<=np.finfo(np.float64).nmant:
        raise RuntimeError("The separate verifier requires extended precision")
    if args.mode=="synthetic":
        synthetic()
    elif args.mode=="merge":
        merge(args)
    else:
        verify_group(args)


if __name__=="__main__":
    main()
