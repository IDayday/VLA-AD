"""Publish lower certificates for the registered real-integrator outer relaxation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from time import monotonic
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog, minimize

from adaptive_metric_data import MENU, PROTOCOLS, box, load_design
from continuous_ranking_cell_data import competitors
from executable_witness import chosen
from features_data import TASK
from features_pack import sha
from smooth_choice_solve import Preference, select_hard_indices
from smooth_choice_verify import Objective


CONTRACT = TASK / "research/kinematic-cell-contract.md"
LOCK = TASK / "records/kinematic-cell-lock.json"
REGISTERED_SHA = "4d41ae74e1da33b42e401205d19862b471e34fb06c33c026d0c89cb9165950e2"
PRIOR = TASK / "runtime/smooth-choice-full2048"
PRIOR_WITNESS = TASK / "runtime/executable-witness/panel-2048/summary-verified.json"
CORPUS = TASK / "runtime/corpus-raw/TRAIN"
ROOT = TASK / "runtime/kinematic-cell/lower"
LOSS = "hard16_regression"
LD = np.longdouble
LOW0, HIGH0 = box()
B = LD(max(np.max(abs(LOW0)), np.max(abs(HIGH0))))
DIR5 = ((5,0),(-5,0),(0,5),(0,-5),(3,4),(3,-4),(-3,4),(-3,-4),
        (4,3),(4,-3),(-4,3),(-4,-3))
DIRECTIONS = tuple((Fraction(x,5),Fraction(y,5)) for x,y in DIR5)
OUTWARD = LD(2) ** -36
NEW_GUARD = LD("1e-8")
EARLY_MARGIN = .011
EPSILON_ROSTER = "kinematic-fixed-12-rational-t-major-v1"


def outward_box():
    lo, hi = LOW0.copy(), HIGH0.copy()
    for _ in range(8):
        lo = np.nextafter(lo, -np.inf)
        hi = np.nextafter(hi, np.inf)
    return lo, hi


LOW, HIGH = outward_box()
MID = (LOW + HIGH) * .5
RAD = (HIGH - LOW) * .5


def as_ld(x):
    return LD(x.numerator) / LD(x.denominator)


def physical_rows(speed):
    """Unscaled physical inequalities A @ phi <= bound, in public zero-based row order."""
    speed = float(speed)
    if not np.isfinite(speed):
        raise ValueError("Expected the actual finite stored ego vx")
    v = Fraction.from_float(min(35.,max(0.,speed)))
    low = [max(Fraction(0), v - 3*t) for t in range(9)]
    high = [min(Fraction(38), v + 3*t) for t in range(9)]
    exact_rows = []
    biases = []
    heading = Fraction(0)

    def coeffs(now, xy, o=(0,0), diff_o=(0,0)):
        x, y = xy
        ox, oy = o
        dx, dy = diff_o
        return {4*now:5*x, 4*now+1:2*y, 4*now+2:Fraction(2,3)*(oy+dy),4*now+3:Fraction(2,3)*(ox+dx),
                4*now-4:-5*x,4*now-3:-2*y,4*now-2:-Fraction(2,3)*dy,4*now-1:-Fraction(2,3)*dx}

    def keep(data, rhs):
        exact_rows.append({i: as_ld(Fraction(x)) for i,x in data.items() if i >= 0 and x})
        biases.append(as_ld(Fraction(rhs)))

    for j in range(8):
        t = j+1
        lower = (low[t-1]+low[t])/4
        upper = (high[t-1]+high[t])/4
        a = min(Fraction(4,5), Fraction(11,25)*upper)
        mid_angle = heading+a/2
        for xy in DIRECTIONS:
            keep(coeffs(j,xy),upper)
        for ox,oy in DIRECTIONS:
            keep(coeffs(j,(0,0),o=(ox,oy)),1-ox)
        for xy in DIRECTIONS:
            keep(coeffs(j,(0,0),diff_o=xy),a)
        for sign in (1,-1):
            keep(coeffs(j,(0,sign)),upper*min(Fraction(1),mid_angle))
        cos_lower = 1-mid_angle*mid_angle/2
        if cos_lower > 0:
            keep(coeffs(j,(-1,0)),-lower*cos_lower)
        center, radius = (lower+upper)/2,(upper-lower)/2
        for x,y in DIRECTIONS:
            keep(coeffs(j,(x,y),o=(-center*x,-center*y)),radius+center*a/2+center*x)
        heading += a
    mat = np.zeros((len(exact_rows),32),dtype=LD)
    for i,row in enumerate(exact_rows):
        for col,val in row.items():
            mat[i,col] = val
    mat *= np.sqrt(LD(8))
    b = np.asarray(biases,dtype=LD)
    b += OUTWARD * (1+np.abs(b)+B*np.sum(np.abs(mat),axis=1))
    return mat,b


def site_rows(points, idx, ids=None):
    sites = competitors(points,idx) if ids is None else np.asarray(ids,dtype=int)
    xyz = np.asarray(points,dtype=LD)
    denom = np.sqrt(((xyz[idx]-xyz[sites])**2).sum(1))
    if np.any(denom <= 0) or not np.isfinite(denom).all():
        raise ValueError("Cell supports must point to a nonidentical original competing site")
    h = (xyz[idx]-xyz[sites])/denom[:,None]
    b = (h*(xyz[idx]+xyz[sites])*.5).sum(1)
    return sites,h,b


def sparse(ids, values, count):
    if (len(ids)!=len(values) or len(set(ids))!=len(ids)
            or any(type(i) is not int or not 0<=i<count for i in ids)):
        raise ValueError("Invalid or duplicated sparse constraint ID")
    z = np.asarray(values,dtype=LD)
    if z.ndim!=1 or not np.isfinite(z).all() or np.any(z<0):
        raise ValueError("Sparse multiplication requires finite nonnegative weights")
    return z


def guarded(obj, index, record, matrix, rhs):
    """Recompute from serialized proof values rather than from a solver result."""
    point = record["tangent"]
    mode = record["type"]
    gamma = sparse(record["gamma_ids"],record["gamma"],len(obj.points))
    mu = sparse(record["physical_ids"],record["physical"],len(rhs))
    _, h, b = site_rows(obj.points,index,record["gamma_ids"])
    if mode == "empty":
        if point is not None or gamma.sum()+mu.sum() <= 0:
            raise ValueError("Empty cells require a nonnegative positive-total mixed support")
        value, g, intercept = LD(0), np.zeros(32,dtype=LD), LD(0)
    else:
        z = np.asarray(point,dtype=LD)
        if z.shape!=(32,) or not np.isfinite(z).all() or np.any(z<LOW) or np.any(z>HIGH):
            raise ValueError("Tangent is outside the expanded box")
        value,g = obj.fn(z,grad=True)
        intercept = value-g@z
    if mode == "prior" and len(mu):
        raise ValueError("The archived wide-box certificate had no physical multiplier")
    idx = np.asarray(record["physical_ids"],dtype=int)
    a,r = matrix[idx],rhs[idx]
    tilt = g-gamma@h+mu@a
    raw = intercept+gamma@b-mu@r+np.where(tilt>=0,LOW,HIGH)@tilt
    if mode == "prior":
        margin = 1+B*(1+gamma.sum()+np.abs(g).sum())+abs(value)
    else:
        margin = (1+abs(value)+B*(1+np.abs(g).sum())
                  + gamma@(1+np.abs(b)+B*np.abs(h).sum(1))
                  + mu@(1+np.abs(r)+B*np.abs(a).sum(1)))
    guard = NEW_GUARD*margin
    lower = raw-guard
    return float(lower if mode=="empty" else max(LD(0),lower)),float(raw),float(guard)


def public_record(obj,index,kind,z,g_ids,g,p_ids,p,a,b,ancestry):
    if kind not in {"prior","empty","tangent"}:
        raise ValueError("Unknown certificate kind")
    proof={"index":int(index),"type":kind,"tangent":None if z is None else np.asarray(z,dtype=float).tolist(),
           "gamma_ids":list(map(int,g_ids)),"gamma":list(map(float,g)),
           "physical_ids":list(map(int,p_ids)),"physical":list(map(float,p)),**ancestry}
    proof["lower"],proof["raw_bound"],proof["guard"]=guarded(obj,index,proof,a,b)
    if not all(np.isfinite(proof[k]) for k in ("lower","raw_bound","guard")):
        raise ValueError("Nonfinite certificate")
    return proof


class Polytope:
    def __init__(self,points,index,a,b):
        sites,h,v = site_rows(points,index)
        self.sites=sites
        self.matrix=np.asarray(np.vstack((-h,a)),dtype=float)
        self.rhs=np.asarray(np.r_[-v,b],dtype=float)
        scaled=self.matrix*RAD
        shift=self.rhs-self.matrix@MID
        self.scale=np.maximum(1.,np.maximum(np.max(np.abs(scaled),axis=1),abs(shift)))
        self.constraints=scaled/self.scale[:,None]
        self.intercept=shift/self.scale
        self.calls=0

    def linear(self,g,*,elastic=False):
        self.calls+=1
        n=self.constraints.shape[1]
        if elastic:
            A=np.column_stack((self.constraints,-np.ones(len(self.intercept))))
            c=np.r_[np.zeros(n),1.]
        else:
            A=self.constraints
            c=g*RAD
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options detected.*")
            fit = linprog(c,A_ub=A,b_ub=self.intercept,
                          bounds=[(-1.,1.)]*n+([(None,None)] if elastic else []),method="highs",
                          options={"threads":1,"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
        if not fit.success or not np.isfinite(fit.x).all():
            return None,None
        multipliers=np.maximum(-fit.ineqlin.marginals,0)/self.scale
        if not np.isfinite(multipliers).all():
            return None,None
        if elastic:
            multipliers/=max(1.,multipliers.sum())
        return np.clip(MID+RAD*fit.x[:n],LOW,HIGH),multipliers

    def refine(self,model,start,steps):
        if not steps:
            return start
        def objective(y):
            f,g=model.evaluate(MID+RAD*y)
            return f,g*RAD
        con={"type":"ineq","fun":lambda y:self.intercept-self.constraints@y,
             "jac":lambda _: -self.constraints}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Values in x were outside bounds")
            fit=minimize(objective,np.clip((start-MID)/RAD,-1.,1.),jac=True,method="SLSQP",
                         constraints=(con,),bounds=[(-1.,1.)]*32,options={"maxiter":steps,"ftol":5e-11})
        return np.clip(MID+RAD*fit.x,LOW,HIGH) if np.isfinite(fit.x).all() else start

    def split(self,total):
        k=len(self.sites)
        g=total[:k]
        p=total[k:]
        return self.sites[g>0],g[g>0],np.flatnonzero(p>0),p[p>0]


def solve_site(obj,model,index,old,record,a,b,steps,early_stop):
    prior_source="cell" if old is not None else "global"
    earlier=record["global"] if old is None else old
    ancestry={"prior_source":prior_source,"prior_lower":float(earlier["lower"])}
    z=np.asarray(earlier["tangent"],dtype=float)
    # When a cell-specific tangent is absent, the verified global tangent has no cell multipliers.
    ids, gam=(earlier["gamma_ids"],earlier["gamma"]) if old is not None else ([],[])
    prior=public_record(obj,index,"prior",z,ids,gam,[],[],a,b,ancestry)
    prior["prior_widened_lower"]=prior["lower"]
    ancestry["prior_widened_lower"]=prior["lower"]
    if early_stop and prior["lower"]>record["physical_upper"]+EARLY_MARGIN:
        return prior,0
    poly=Polytope(obj.points,index,a,b)
    _,gradient=model.evaluate(z)
    point,dual=poly.linear(gradient)
    if dual is None:
        _,mixture=poly.linear(None,elastic=True)
        if mixture is not None:
            proof=public_record(obj,index,"empty",None,*poly.split(mixture),a,b,ancestry)
            if proof["lower"]>0:
                return proof,poly.calls
        return prior,poly.calls
    proof=public_record(obj,index,"tangent",z,*poly.split(dual),a,b,ancestry)
    best=max((prior,proof),key=lambda r:r["lower"])
    if (not steps or early_stop and best["lower"]>record["physical_upper"]+EARLY_MARGIN):
        return best,poly.calls
    old_point=earlier["primal"]
    if old_point is not None:
        old_point=np.asarray(old_point,dtype=float)
        if ((poly.matrix@old_point)<=poly.rhs+1e-10).all() and model.evaluate(old_point)[0]<model.evaluate(point)[0]:
            point=old_point
    refined=poly.refine(model,point,steps)
    _,gradient=model.evaluate(refined)
    _,dual=poly.linear(gradient)
    if dual is not None:
        proof=public_record(obj,index,"tangent",refined,*poly.split(dual),a,b,ancestry)
        best=max((best,proof),key=lambda r:r["lower"])
    return best,poly.calls


def solve_row(job,poses,speed,prior,steps,early_stop):
    a,b=physical_rows(speed)
    output=[]
    for protocol in PROTOCOLS:
        q=job["scores"][protocol]
        source,old=prior[protocol]
        if any(old[k]!=job[k] for k in ("row","token","pair_id","session")):
            raise ValueError("Wrong prior row for kinematic continuation")
        expected=select_hard_indices(poses,q)
        if old["hard_edges"]!=expected.tolist():
            raise ValueError("Original ordered hard16 indices no longer match the actual Torch selection")
        model=Preference(job["points"],q,expected,LOSS)
        obj=Objective(job["points"],q,LOSS,old["hard_edges"])
        original={r["index"]:r for r in old["high_cells"]}
        high=np.flatnonzero(q>=q.max()-.05).tolist()
        if len(original)!=len(old["high_cells"]) or set(original)-set(high):
            raise ValueError("Prior source claims a wrong or duplicate high cell")
        outputs=[]
        solves=0
        for k in high:
            cert,cost=solve_site(obj,model,k,original.get(k),old,a,b,steps,early_stop)
            outputs.append(cert)
            solves+=cost
        output.append({**{k:job[k] for k in ("row","token","pair_id","session")},"protocol":protocol,
            "loss":LOSS,"cells":outputs,"hard_edges":old["hard_edges"],"initial_speed_mps":min(35.,max(0.,float(speed))),
            "physical_row_count":len(b),"prior_shard":source,"prior_physical_upper":old["physical_upper"],"linear_solves":solves})
    return output


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    with gzip.open(path,"rt") as f:
        yield from map(json.loads,f)


def prior_archive(jobs,selected,design):
    prior_sha=sha(PRIOR/"summary-verified.json")
    old=read(PRIOR/"summary-verified.json")
    if (old["status"],old["population"],old["scenes"],old["proofs"],old["optimizer_calls"],old["contract_sha256"])!=(
            "SMOOTH_TRAJECTORY_BOUND_AUDIT_COMPLETE","TRAIN",2048,12288,0,
            sha(TASK/"research/smooth-decision-contract.md")):
        raise ValueError("The complete independently signed smooth TRAIN archive is required")
    expected_panel={j["row"] for j in jobs}
    target={j["row"] for j in selected}
    unique=set()
    pairs={}
    binding={}
    refs=old["shard_verification_sha256"]
    if set(refs)!={f"shard-{i:03d}-verified.json" for i in range(16)}:
        raise ValueError("Expected the original 16 independent proof shards")
    for name,want in sorted(refs.items()):
        marker=PRIOR/name
        meta=marker.with_name(name.replace("-verified",""))
        data=meta.with_suffix(".jsonl.gz")
        v=read(marker)
        m=read(meta)
        seen=set(m["rows"])
        if (sha(marker)!=want or sha(meta)!=v["metadata_sha256"] or len(seen)!=len(m["rows"])
                or v["status"]!="PASS_INDEPENDENT_SMOOTH_PROOF_AUDIT" or v["optimizer_calls"]!=0
                or v["panel_scenes"]!=2048 or v["proof_count"]!=6*len(seen)
                or v["scene_design"]!=design["sources_sha256"]
                or v["source_sha256"]!=sha(TASK/"src/smooth_choice_verify.py")
                or m["source_sha256"]!=sha(TASK/"src/smooth_choice_solve.py")
                or m["proofs_sha256"]!=v["raw_proof_sha256"]
                or seen&unique):
            raise ValueError(f"Changed registered prior shard: {data.name}")
        unique.update(seen)
        relevant=seen&target
        if not relevant:
            continue
        if sha(data)!=v["raw_proof_sha256"]:
            raise ValueError(f"Original raw parent certificates changed: {data.name}")
        for r in lines(data):
            if r["row"] in relevant and r["loss"]==LOSS:
                key=r["row"],r["protocol"]
                if key in pairs or key[1] not in PROTOCOLS:
                    raise ValueError("Duplicate parent hard-regression proof")
                pairs[key]=(data.name,r)
        binding[data.name]={"raw_proof_sha256":v["raw_proof_sha256"],"raw_metadata_sha256":v["metadata_sha256"],
                            "independent_prior_receipt_sha256":want}
    if unique!=expected_panel or set(pairs)!={(r,v) for r in target for v in PROTOCOLS}:
        raise ValueError("Missing original row/version coverage")
    return {r:{v:pairs[r,v] for v in PROTOCOLS} for r in target},{
        "directory":str(PRIOR),"verified_summary_sha256":prior_sha,
        "previous_executable_witness_complete_sha256":sha(PRIOR_WITNESS),"shards":binding}


def initial_speeds(jobs):
    source=read(CORPUS/"complete.json")
    if (source["split"],source["rows"],source["is_full"])!=("TRAIN",85813,True):
        raise ValueError("Expected original TRAIN observations")
    tokens=np.load(CORPUS/"token.npy",allow_pickle=False)
    aux=np.load(CORPUS/"aux.npy",mmap_mode="r",allow_pickle=False)
    sessions=np.load(CORPUS/"session.npy",allow_pickle=False)
    if (tokens.shape!=(85813,) or sessions.shape!=(85813,) or aux.shape!=(85813,24) or aux.dtype!=np.float32
            or len(set(tokens))!=85813
            or __import__("hashlib").sha256("\n".join(tokens).encode()).hexdigest()!=source["token_sha256"]):
        raise ValueError("Changed TRAIN observations or row identity")
    table={str(t):i for i,t in enumerate(tokens)}
    speeds={}
    for j in jobs:
        i=table[j["token"]]
        if sessions[i]!=j["session"] or not np.isfinite(aux[i,16]):
            raise ValueError("Actual TRAIN ego vx or recording did not match the parent row")
        speeds[j["row"]]=float(aux[i,16])
    identity={k:sha(CORPUS/k) for k in ("complete.json","token.npy","session.npy","aux.npy")}
    return speeds,{"root":str(CORPUS),"sha256":identity,"raw_aux_index":16,"ego_vx_clamp":[0,35]}


def registered_contract():
    r=read(LOCK)
    if sha(CONTRACT)!=REGISTERED_SHA or r["sha256"]!=REGISTERED_SHA or r["prior_sha256"]!=sha(PRIOR_WITNESS):
        raise ValueError("The frozen kinematic contract or previous completed witness study changed")
    return REGISTERED_SHA


def process(payload):
    return solve_row(*payload)


def run(panel,group,groups,workers,refine_steps,early_stop):
    import torch

    start=monotonic()
    setup=registered_contract()
    if not 1<=workers<=min(32,len(os.sched_getaffinity(0))) or not 0<=group<groups<=panel//2:
        raise ValueError("Choose nonempty intact-pair shards and available dedicated CPUs")
    if not 0<=refine_steps<=64:
        raise ValueError("The optional SLSQP search budget must be 0–64 iterations")
    jobs,design=load_design()
    sub=sorted(chosen(jobs,panel,group,groups),key=lambda x:x["row"])
    prior,ancestry=prior_archive(jobs,sub,design)
    speeds,aux=initial_speeds(sub)
    with np.load(MENU/"BANK.npz",allow_pickle=False) as w:
        bank=w["poses"]
    base=ROOT/f"panel-{panel}"
    base.mkdir(parents=True,exist_ok=True)
    output=base/f"group-{group:02d}"
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    counts=Counter()
    solve_count=0
    work=[(j,bank[j["ids"]],speeds[j["row"]],prior[j["row"]],refine_steps,early_stop) for j in sub]
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-",dir=base) as folder:
        staging=Path(folder)/"product"
        staging.mkdir()
        path=staging/"proofs.jsonl.gz"
        solve_start=monotonic()
        with path.open("xb") as raw:
            with gzip.GzipFile(filename="",fileobj=raw,mode="wb",compresslevel=4,mtime=0) as f:
                def emit(done):
                    nonlocal solve_count
                    for pair in done:
                        for r in pair:
                            solve_count+=r["linear_solves"]
                            counts.update(c["type"] for c in r["cells"])
                            f.write((json.dumps(r,allow_nan=False,separators=(",",":"))+"\n").encode())
                if workers==1:
                    emit(map(process,work))
                else:
                    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
                        emit(pool.map(process,work))
        meta={"status":"KINEMATIC_OUTER_LOWER_PROOFS_WRITTEN","split":"TRAIN","loss":LOSS,
              "panel":panel,"group":group,"groups":groups,"rows":[j["row"] for j in sub],
              "proofs_sha256":sha(path),"contract_sha256":setup,"source_sha256":sha(Path(__file__)),
              "prior_sources":ancestry,"design":design,"aux_source":aux,"constraint_order":EPSILON_ROSTER,
              "box_outward_binary64_nextafter_count":8,"workers":workers,"slsqp_search_limit":refine_steps,
              "early_stop_at_old_physical_upper_plus":EARLY_MARGIN if early_stop else None,
              "heuristic_uses_only_old_physical_U":True,"cell_certificate_counts":dict(counts),"linear_solves":solve_count,
              "solve_seconds":monotonic()-solve_start,"wall_seconds":monotonic()-start}
        (staging/"solve.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
        staging.rename(output)
    print(json.dumps({k:meta[k] for k in ("status","panel","group","cell_certificate_counts","linear_solves","solve_seconds","wall_seconds")}),
          flush=True)


def synthetic():
    rng=np.random.default_rng(270425)
    worst=-np.inf
    speeds=np.array([-1.,0.,.25,2.,7.,22.,35.,38.],dtype=LD)
    motion_count=0
    for speed in speeds:
        for previous_yaw_rate in (-.42,0.,.42):
            logits=np.asarray(rng.uniform(-12,12,(256,8,2)),dtype=LD)
            speed0=min(LD(35),max(LD(0),speed))
            prem = np.clip(previous_yaw_rate/(speed0+1),LD("-.18"),LD(".18"))
            d_v=LD(3)*np.tanh(logits[...,0])
            v=np.concatenate((np.full((len(logits),1),speed0,dtype=LD),np.clip(speed0+np.cumsum(d_v,axis=1),0,38)),axis=1)
            distance=(v[:,1:]+v[:,:-1])/4
            curve=LD(".26")*np.tanh(logits[...,1])+prem*np.exp(-np.arange(1,9,dtype=LD)/2)
            dv=np.clip(curve*distance,LD("-.8"),LD(".8"))
            yaw=np.cumsum(dv,axis=1)
            center=yaw-dv/2
            x=np.cumsum(distance*np.cos(center),axis=1)
            y=np.cumsum(distance*np.sin(center),axis=1)
            z=np.stack((x/5,y/2,LD("1.5")*np.sin(yaw),LD("1.5")*(np.cos(yaw)-1)),axis=-1).reshape(-1,32)/np.sqrt(LD(8))
            a,b=physical_rows(speed)
            worst=max(worst,np.max(z@a.T-b))
            if not np.all((z>=LOW)&(z<=HIGH)) or not np.all(z@a.T<=b):
                raise AssertionError("Real integrated trajectory escaped its physical convex outer relaxation")
            motion_count+=len(z)
    # Reproducible exact unit directions and an analytic high-speed forward constraint.
    if len(DIRECTIONS)!=12 or any(x*x+y*y!=1 for x,y in DIRECTIONS):
        raise AssertionError("Directions must remain twelve exact rational unit vectors")
    a,b=physical_rows(20.)
    if a[38,0]!=-5*np.sqrt(LD(8)) or a[38].astype(bool).sum()!=1 or b[38]>=0:
        raise AssertionError("Forward row indexing or high-speed lower displacement failed")
    p=np.zeros((64,32)); p[0,0]=-1.5
    q=np.zeros(64); q[0]=1.
    hard=np.stack((np.zeros(16,dtype=int),np.arange(1,17)),axis=1)
    obj=Objective(p,q,LOSS,hard.tolist())
    f=Preference(p,q,hard,LOSS)
    old={"tangent":[0.]*32,"gamma_ids":[],"gamma":[],"lower":0.,"primal":[0.]*32}
    archive={"global":old,"physical_upper":1.}
    empty,n=solve_site(obj,f,0,old,archive,a,b,12,False)
    if (empty["type"]!="empty" or empty["lower"]<=0 or not empty["gamma_ids"] or not empty["physical_ids"]):
        raise AssertionError("Backward high-speed Voronoi site needs a strict mixed support proof")
    malformed={**empty,"gamma":[-empty["gamma"][0],*empty["gamma"][1:]]}
    try:
        guarded(obj,0,malformed,a,b)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed negative multiplier was accepted")
    a0,b0=physical_rows(0.)
    d,_=solve_site(obj,f,1,old,archive,a0,b0,12,False)
    if d["type"]=="empty" or d["lower"]>float(obj.fn(np.zeros(32))):
        raise AssertionError("Feasible rest at origin must not be excluded")
    return {"status":"PASS_KINEMATIC_SOLVER_SYNTHETIC","real_relaxation_random_analytic_trajectories":motion_count,
            "max_guarded_physical_residual":float(worst),"positive_empty_gap":empty["lower"],"empty_linear_solves":n,
            "tangent_feasible_at_rest_lower":d["lower"],"bad_multiplier_rejected":True,
            "distinct_unit_directions":[list(d) for d in DIR5],"contract_sha256":registered_contract()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    cmd=ap.add_subparsers(dest="command",required=True)
    test=cmd.add_parser("synthetic")
    test.add_argument("--receipt",type=Path)
    fit=cmd.add_parser("solve")
    fit.add_argument("--panel",type=int,choices=(4,512,2048),required=True)
    fit.add_argument("--group",type=int,default=0)
    fit.add_argument("--groups",type=int,default=1)
    fit.add_argument("--workers",type=int,default=8)
    fit.add_argument("--slsqp-steps",type=int,default=28)
    fit.add_argument("--no-early-stop",action="store_true")
    a=ap.parse_args()
    if a.command=="solve":
        return run(a.panel,a.group,a.groups,a.workers,a.slsqp_steps,not a.no_early_stop)
    r=synthetic()
    if a.receipt:
        p=a.receipt.resolve()
        if p.parent!=TASK/"records" or not p.name.startswith("kinematic-cell-solve-"):
            raise ValueError("Use a new task-local kinematic-cell-solve-* receipt")
        with p.open("x") as f:
            json.dump(r,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        print(json.dumps(r))


if __name__=="__main__":
    main()
