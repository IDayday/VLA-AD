"""Solve the frozen full, common-low and two-edge ranking halfspace problems."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from time import monotonic
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from high_low_witness_data import (BAND, GAP, GUARD, NO, PROTOCOLS, TOL, UNKNOWN, YES,
                                  action_detail, box, group_root, load_group, put, sha)
from preference_feasibility import constraints


def status(lower, upper):
    if lower is not None and lower > TOL:
        return YES
    if upper <= TOL:
        return NO
    return UNKNOWN


def support(h, low, high):
    return np.maximum(h * low, h * high).sum(axis=-1)


def replay_primal(h, b, z):
    if not len(b):
        return 0.
    return float(np.max(b.astype(np.longdouble) - h.astype(np.longdouble) @ z.astype(np.longdouble)))


def replay_dual(h, b, weights, low, high):
    w = weights.astype(np.longdouble)
    w /= w.sum()
    n = w @ h.astype(np.longdouble)
    return float(w @ b.astype(np.longdouble) - support(n, low.astype(np.longdouble), high.astype(np.longdouble)))


def optimize(h, b, low, high, candidate=None):
    center, radius = (high+low)/2, (high-low)/2
    d = len(center)
    point = center if candidate is None else np.asarray(candidate, dtype=np.float64)
    upper = replay_primal(h, b, point)
    single_raw = b - support(h, low, high)
    bound = float(single_raw.max()) if len(single_raw) else 0.
    dual = None
    solver_slack, method = None, "in_box_candidate"
    if candidate is None or upper + GUARD > TOL:
        if len(h):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options detected.*")
                lp = linprog(np.r_[np.zeros(d), 1.], A_ub=np.column_stack((-h * radius, -np.ones(len(b)))),
                             b_ub=h @ center - b, bounds=[(-1.,1.)] * d + [(None,None)], method="highs",
                             options={"threads":1,"dual_feasibility_tolerance":1e-8,"primal_feasibility_tolerance":1e-8})
            if lp.success:
                z = np.clip(center + radius * lp.x[:d], low, high)
                p = replay_primal(h,b,z)
                if p <= upper:
                    point, upper = z, p
                w = np.maximum(-lp.ineqlin.marginals, 0.)
                if w.sum() > 0.:
                    w /= w.sum()
                    value = replay_dual(h,b,w,low,high)
                    if value >= bound - GUARD / 4:
                        bound = value
                        dual = w.tolist()
                solver_slack, method = float(lp.fun), "highs"
            else:
                method = f"highs_status_{lp.status}_using_primal_candidate"
        else:
            method = "no_edges"
    lower, upper_guarded = bound-GUARD, upper+GUARD
    if lower > upper_guarded:
        raise ArithmeticError("Checked dual exceeds its checked physical primal")
    return dict(state=status(lower,upper_guarded),point=np.asarray(point).tolist(),upper_raw=upper,
                upper_bound=upper_guarded,dual_weights=dual,lower_raw=bound,lower_bound=lower,
                solver_slack=solver_slack,method=method)


def pair_maxima(h, b, low, high):
    """Exact breakpoint enumeration in float64, with guarded outward brackets."""
    i,j = np.triu_indices(len(b),1)
    value = np.empty(len(i),dtype=np.float64)
    mixing = np.empty_like(value)
    for offset in range(0,len(i),128):
        part = slice(offset,offset+128)
        a,c = h[i[part]],h[j[part]]
        opposites = ((a>0)&(c<0)) | ((a<0)&(c>0))
        ratios = np.divide(np.abs(c),np.abs(a)+np.abs(c),out=np.zeros_like(a),where=opposites)
        knots = np.column_stack((np.zeros(len(a)),np.ones(len(a)),ratios))
        mixed = knots[:,:,None] * a[:,None] + (1.-knots[:,:,None]) * c[:,None]
        objective = knots*b[i[part],None] + (1.-knots)*b[j[part],None] - support(mixed,low,high)
        chosen = objective.argmax(axis=1)
        rows = np.arange(len(a))
        value[part],mixing[part] = objective[rows,chosen],knots[rows,chosen]
    return i,j,value,mixing


def pair_record(h, b, low, high, high_positions, i, j, value, weight):
    weights = np.array([weight,1.-weight],dtype=np.float64)
    raw = replay_dual(h[[i,j]],b[[i,j]],weights,low,high)
    if abs(value-raw)>GUARD/4:
        raise ArithmeticError("Selected endpoint/root exceeds its independent precision guard")
    return dict(high_positions=[int(high_positions[i]),int(high_positions[j])],weights=weights.tolist(),
                maximizing_value=float(value),lower_raw=raw,lower_bound=raw-GUARD,upper_bound=float(value)+GUARD,
                state=status(raw-GUARD,value+GUARD))


def evaluate_pairs(h,b,low,high,top):
    total = len(h)*(len(h)-1)//2
    i,j,values,weights = pair_maxima(h,b,low,high)
    assert len(values)==total
    if total==0:
        return dict(total=0,checked=0,implied_by_star_primal=0,infeasible=0,feasible=0,unresolved=0,best=None)
    k = int(np.argmax(values))
    npos = int(np.count_nonzero(values-GUARD>TOL))
    nneg = int(np.count_nonzero(values+GUARD<=TOL))
    return dict(total=total,checked=total,implied_by_star_primal=0,infeasible=npos,feasible=nneg,
                unresolved=total-npos-nneg,best=pair_record(h,b,low,high,top,i[k],j[k],values[k],weights[k]))


def minimum_category(global_state, stars):
    single = [s["single"] for s in stars]
    if any(s["state"]==YES for s in single):
        return "single_edge"
    if any(s["state"]==UNKNOWN for s in single):
        return "unresolved"
    if any(s["pairs"]["infeasible"] for s in stars):
        return "two_same_low"
    if any(s["pairs"]["unresolved"] for s in stars):
        return "unresolved"
    if any(s["certificate"]["state"]==YES for s in stars):
        return "three_or_more_same_low"
    if any(s["certificate"]["state"]==UNKNOWN for s in stars):
        return "unresolved"
    if global_state==YES:
        return "multiple_lows"
    return "global_feasible_at_tolerance" if global_state==NO else "unresolved"


def decompose(h,b,top,bot,low,high,points):
    global_certificate = optimize(h,b,low,high)
    center = (low+high)/2
    candidates = np.concatenate((np.asarray(global_certificate["point"])[None],center[None],
                                 np.clip(points,low,high)))
    stars = []
    for l in np.unique(bot):
        mask = np.flatnonzero(bot==l)
        a,z,ids = h[mask], b[mask], top[mask]
        trial = candidates[0] if global_certificate["state"]==NO else candidates[np.argmin((z[:,None]-a @ candidates.T).max(axis=0))]
        certificate = optimize(a,z,low,high,trial)
        edge_values = z-support(a,low,high)
        strongest = int(np.argmax(edge_values))
        value = float(edge_values[strongest])
        single = dict(high_position=int(ids[strongest]),value=value,lower_bound=value-GUARD,
                      upper_bound=value+GUARD,state=status(value-GUARD,value+GUARD))
        if certificate["state"]==NO:
            implied = len(ids)*(len(ids)-1)//2
            pairs = dict(total=implied,checked=0,implied_by_star_primal=implied,infeasible=0,
                         feasible=implied,unresolved=0,best=None)
        else:
            pairs = evaluate_pairs(a,z,low,high,ids)
        stars.append(dict(low_position=int(l),high_positions=ids.tolist(),certificate=certificate,single=single,pairs=pairs))
    if global_certificate["state"]==NO and any(s["certificate"]["state"]!=NO for s in stars):
        raise ArithmeticError("A global feasible point must satisfy every star at the same tolerance")
    category = minimum_category(global_certificate["state"],stars)
    best = [dict(low_position=s["low_position"],**s["pairs"]["best"])
            for s in stars if s["pairs"]["best"] is not None]
    strongest_pair = max(best,key=lambda p:(p["lower_raw"],-p["low_position"],-p["high_positions"][0],
                                           -p["high_positions"][1]),default=None)
    return dict(global_certificate=global_certificate,stars=stars,minimum_category=category,strongest_pair=strongest_pair)


def analyze(job):
    low,high = box()
    all_results = {}
    for version in PROTOCOLS:
        scores = job["scores"][version]
        h,b,top,bot = constraints(job["points"],scores,GAP,True,0.)
        num_raw_edges = np.count_nonzero((scores[:,None]>=scores.max()-BAND)&(scores[:,None]-scores>=GAP))
        result = decompose(h,b,top,bot,low,high,job["points"])
        original = job["historical"][version]
        current = result["global_certificate"]["solver_slack"]
        current_optimum = 0. if len(b)==0 else current
        if original["edges"]!=len(b) or current_optimum is None or abs(original["slack"]-current_optimum)>2e-6:
            raise ArithmeticError(f"Historical top LP not reproduced at {job['row']} {version}")
        result.update(edge_count=len(b),discarded_degenerate_edges=int(num_raw_edges-len(b)),
                      historical=dict(edge_count=original["edges"],slack=original["slack"],
                                      dual_lower=original["dual_lower"],certified=original["certified"],
                                      fresh_slack_delta=float(current_optimum-original["slack"])))
        pair = result["strongest_pair"]
        if pair is not None:
            l = pair["low_position"]
            corresponding = [int(np.flatnonzero((bot==l)&(top==i))[0]) for i in pair["high_positions"]]
            pair["primal"] = optimize(h[corresponding],b[corresponding],low,high)
            pair["actions"] = {role:action_detail(job,i) for role,i in
                               zip(("low","high_1","high_2"),[l,*pair["high_positions"]],strict=True)}
        all_results[version] = result
    return {**{k:job[k] for k in ("row","token","session","pair_id")},"protocols":all_results}


def run(args):
    start = monotonic()
    jobs,provenance = load_group(args.group,args.groups,args.mode=="smoke")
    out = group_root(args.group,args.groups,args.mode=="smoke")
    out.mkdir(parents=True,exist_ok=False)
    path = out/"witnesses.jsonl.gz"
    with gzip.open(path,"wt",compresslevel=3) as stream:
        if args.workers==1:
            iterator=map(analyze,jobs)
            for row in iterator:
                stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        else:
            with ProcessPoolExecutor(args.workers) as pool:
                for row in pool.map(analyze,jobs,chunksize=2):
                    stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    receipt = dict(status="SOLVED_PENDING_INDEPENDENT_REPLAY",provenance=provenance,witnesses_sha256=sha(path),
                   rows=len(jobs),elapsed_s=monotonic()-start,workers=args.workers)
    put(out/"solved.json",receipt)
    print(json.dumps({"rows":len(jobs),"elapsed_s":receipt["elapsed_s"],"root":str(out)}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","solve"))
    parser.add_argument("--group",type=int,default=0)
    parser.add_argument("--groups",type=int,default=4)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    if args.mode=="smoke":
        args.group,args.groups=0,1
    if not 0<=args.group<args.groups<=32 or not 1<=args.workers<=32:
        parser.error("Invalid fixed group or worker count")
    run(args)


if __name__=="__main__":
    main()
