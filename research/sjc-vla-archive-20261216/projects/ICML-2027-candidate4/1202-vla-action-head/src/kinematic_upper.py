"""Outward interval upper witnesses from the frozen real-output TRAIN archives."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import mpmath
import numpy as np
import torch

from adaptive_metric_data import MENU, PROTOCOLS, TASK, box, embed, load_design
from executable_witness_verify import (FIXED_NAMES, PRIMARY_SHA, filename, load_archive, load_primary,
                                        paired_panel, require_same_bits)
from features_pack import sha
from kinematic_upper_math import (INTERVAL_DPS, box_check, enclosure, fp32_bits, high_cell, integrate,
                                  interval_difference, interval_rows, prepare_objective, projection_check,
                                  rank_proof, regression_loss, setup)
from smooth_choice_physical import load_corpus, observations
from smooth_choice_verify import Objective, atomic, select_hard_indices


ROOT=TASK/"runtime/kinematic-cell/upper"
CONTRACT=TASK/"research/kinematic-cell-contract.md"
LOCK=TASK/"records/kinematic-cell-lock.json"
CONTRACT_SHA="4d41ae74e1da33b42e401205d19862b471e34fb06c33c026d0c89cb9165950e2"
EXECUTABLE=TASK/"runtime/executable-witness"
PRIOR=EXECUTABLE/"panel-2048"
KIND="hard16_regression"
TOLS=(1e-5,1e-3,1e-2)
WIDEN_ULPS=8
SHORTLIST=8
WORKER=None


class ReplayUncertain(ArithmeticError):
    """A submitted row does not replay bitwise on this CPU."""


def read(path):
    return json.loads(path.read_bytes())


def write_rows(path,rows):
    tmp=path.with_name(f".{path.name}-{uuid4().hex}")
    try:
        with gzip.open(tmp,"xt",compresslevel=3) as stream:
            for row in rows:
                stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def rows_from(path):
    with gzip.open(path,"rt") as stream:
        for raw in stream:
            yield json.loads(raw)


def inputs():
    guard=read(LOCK)
    if guard["sha256"]!=CONTRACT_SHA or sha(CONTRACT)!=CONTRACT_SHA:
        raise ValueError("Registered kinematic-cell contract changed")
    reference=PRIOR/"summary-verified.json"
    if sha(reference)!=guard["prior_sha256"]:
        raise ValueError("Immutable full executable-witness summary changed")
    summary=read(reference)
    if (summary["status"],summary["split"],summary["panel"],summary["checkpoint_sha256"],summary["optimizer_calls"])!=(
            "COMPLETE_INDEPENDENT_EXECUTABLE_WITNESS_AUDIT","TRAIN",2048,PRIMARY_SHA,0):
        raise ValueError("Expected independent full archival real actor verification")
    for name in ("src/adaptive_metric_data.py","src/smooth_choice_verify.py","src/smooth_choice_physical.py"):
        if summary["source_sha256"][name]!=sha(TASK/name):
            raise ValueError("An inherited action, observation or hard-edge interpretation changed")
    path=PRIOR/"per-scene-verified.jsonl.gz"
    if sha(path)!=summary["per_scene_sha256"]:
        raise ValueError("Signed per-scene executable evidence changed")
    return summary,path,{"contract_sha256":CONTRACT_SHA,"contract_lock_sha256":sha(LOCK),
                         "full_prior_summary_sha256":guard["prior_sha256"],
                         "full_prior_rows_sha256":summary["per_scene_sha256"]}


def code_signature():
    entries=("kinematic_upper.py","kinematic_upper_math.py","adaptive_metric_data.py","executable_witness_verify.py",
             "continuous.py","direct_actor.py","smooth_choice_verify.py","smooth_choice_physical.py")
    return {f"src/{name}":sha(TASK/"src"/name) for name in entries}


def selected_prior(path,jobs):
    scene_index={j["row"]:j for j in jobs}
    seen={}
    for record in rows_from(path):
        key=record["row"]
        if key not in scene_index:
            continue
        job=scene_index[key]
        if (key in seen or any(record[k]!=job[k] for k in ("row","token","session","pair_id"))
                or not record["execution"]["all_poses_bit_exact"]):
            raise ValueError("Unverified, duplicated or changed registered prior row")
        seen[key]=record
    if seen.keys()!=scene_index.keys():
        raise ValueError("A required scene is absent from the full verified archive")
    return seen


def expanded_box():
    lo,hi=box()
    for _ in range(WIDEN_ULPS):
        lo=np.nextafter(lo,-np.inf)
        hi=np.nextafter(hi,np.inf)
    return lo,hi


class SceneReplay:
    def __init__(self,actor,obs,archive):
        self.actor=actor
        self.obs=obs
        self.archive=archive
        self.layer=actor.control[-1][-1]
        self.names=archive["names"].tolist()
        self.name_idx={name:i for i,name in enumerate(self.names)}
        self.cache={}
        self.head_weight=self.layer.weight.detach().numpy().copy()
        self.head_bias=self.layer.bias.detach().numpy().copy()
        self.aux=obs[2].numpy()[0].copy()
        self.original_box=box()
        self.real_box=expanded_box()
        i=self.name_idx["base"]
        require_same_bits(self.head_weight, archive["weights"][i], "frozen head weight")
        require_same_bits(self.head_bias, archive["bias"][i], "frozen head bias")
        self.H,self.base_logits,_=self.capture("base")
        self.aug=np.column_stack((self.H,np.ones(8,dtype=np.float32)))
        self.rank=rank_proof(self.aug)
        self.definite_bad=False

    @torch.inference_mode()
    def capture(self,name):
        ix=self.name_idx[name]
        w,b=self.archive["weights"][ix],self.archive["bias"][ix]
        saved=[]
        def capture(_,args,out):
            saved.append((args[0].detach().numpy().copy(),out.detach().numpy().copy()))
        hook=self.layer.register_forward_hook(capture)
        try:
            self.layer.weight.copy_(torch.from_numpy(w))
            self.layer.bias.copy_(torch.from_numpy(b))
            poses=self.actor(*self.obs).detach().numpy()[0].copy()
        finally:
            self.layer.weight.copy_(torch.from_numpy(self.head_weight))
            self.layer.bias.copy_(torch.from_numpy(self.head_bias))
            hook.remove()
        if len(saved)!=1 or any(a.dtype!=np.float32 for a in saved[0]) or (
            saved[0][0].shape,saved[0][1].shape)!=((1,8,192),(1,8,2)) or not np.isfinite(saved[0][1]).all():
            raise ReplayUncertain("Actual frozen head did not reproduce the finite 8x2 output hook")
        try:
            require_same_bits(poses,self.archive["poses"][ix],name+" archived FP32 trajectory")
        except ValueError as error:
            raise ReplayUncertain(str(error)) from error
        return saved[0][0][0],saved[0][1][0],poses

    def trajectory(self,name):
        if name not in self.cache:
            try:
                if name=="base":
                    hid,logits,poses=self.H,self.base_logits,self.archive["poses"][self.name_idx["base"]]
                else:
                    hid,logits,poses=self.capture(name)
                    require_same_bits(hid,self.H,name+" actual frozen prefix")
            except (ReplayUncertain,ValueError) as error:
                self.cache[name]={"status":"fp32_replay_unresolved","reason":str(error)}
                return self.cache[name]
            phi,motion=integrate(self.aux,logits)
            self.cache[name]=dict(status="integrated",logits=logits,fp32_poses=poses,phi=phi,motion=motion,
                                  inside_original=box_check(phi,self.original_box),
                                  inside_expanded=box_check(phi,self.real_box))
        return self.cache[name]

    def eligible(self,name):
        step=self.trajectory(name)
        if step["status"]!="integrated" or not step["inside_expanded"]:
            return None
        if "physical" not in step:
            step["physical"]=projection_check(self.aux,step["motion"])
        if step["physical"]["definite_violation"]:
            self.definite_bad=True
        if not step["physical"]["physical_projection_verified"]:
            return None
        return step


def portable_witness(name,step,loss,old_objective,marked=None):
    previous_phi=embed(step["fp32_poses"][None])[0]
    previous_loss=float(old_objective.fn(previous_phi))
    output=dict(name=name,logits_u32=fp32_bits(step["logits"]).tolist(),
                fp32_pose_sha256=hashlib.sha256(fp32_bits(step["fp32_poses"]).tobytes()).hexdigest(),
                phi_interval=interval_rows(step["phi"]),
                xy_yaw_unwrapped_interval=interval_rows([a for row in step["motion"] for a in row[:3]]),
                inside_original_dyadic_box=step["inside_original"],inside_expanded_8ulp_box=step["inside_expanded"],
                loss_interval=loss,physical=step["physical"],
                legacy_fp32_output_loss_diagnostic=previous_loss,
                max_abs_real_vs_fp32_loss_diagnostic=max(abs(x-previous_loss) for x in loss),
                max_abs_real_vs_fp32_pose_xy_m=interval_difference(step["fp32_poses"][:,:2].ravel(),
                                                                   [a for row in step["motion"] for a in row[:2]]),
                max_abs_real_vs_fp32_phi=interval_difference(previous_phi,step["phi"]))
    if marked is not None:
        output["closed_cell"]=marked
        output["high_slot"]=marked["high_slot"]
    return output


def reach_priority(names,replayed,points,high):
    metrics={}
    for name in names:
        ix=replayed.name_idx[name]
        z=embed(replayed.archive["poses"][ix:ix+1])[0]
        d=np.square(points-z).sum(1)
        j=high[np.argmin(d[high])]
        distinct=np.any(points!=points[j],axis=1)
        metrics[name]=float((d[distinct]-d[j]).min()) if distinct.any() else 1.e100
    return sorted(names,key=lambda n:(-metrics[n],n))


def intended_names(version,prior):
    base=set(FIXED_NAMES)
    base.update(f"{version}-{KIND}-start{i}" for i in range(6))
    base.update(f"{version}-high{j:02d}-start{i}" for j in prior["target_slots"] for i in range(2))
    if len(base)!=prior["all_nominal_candidates"]:
        raise ValueError("Expected the exact previously verified per-objective scope")
    return base


def objective_witness(job,version,replay,prior,hard):
    q=job["scores"][version]
    high=np.flatnonzero(q>=q.max()-.05)
    if high.tolist()!=prior["high_slots"]:
        raise ValueError("The original high-return membership changed")
    scope=intended_names(version,prior)
    old=prior["objective_upper_by_witness"]
    recorded=prior["reachable_high_witness_names"]
    if not scope.issubset(replay.name_idx) or not set(old).issubset(scope) or not set(recorded).issubset(scope):
        raise ValueError("An archived candidate crossed the sealed same-loss/variant exposure")
    # A short list of low-loss archived trajectories yields a valid upper; a full fallback preserves
    # physical feasibility if that list fails, and ensures high-cell witness search covers the eligible scope.
    objective=prepare_objective(job["points"],q,hard)
    old_objective=Objective(job["points"],q,KIND,hard)
    priority=sorted(scope,key=lambda n:(old.get(n,np.inf),n))
    values={}
    attempted=set()
    def score(name):
        if name not in attempted:
            attempted.add(name)
            candidate=replay.eligible(name)
            if candidate is not None:
                values[name]=enclosure(regression_loss(candidate["phi"],objective))
        return values.get(name)
    for name in priority[:SHORTLIST]:
        score(name)
    if not values:
        for name in priority[SHORTLIST:]:
            if score(name) is not None:
                break
    high_name,closed=None,None
    tried_high=0
    preferred=reach_priority(recorded,replay,job["points"],high)
    search=preferred+reach_priority(scope-set(preferred),replay,job["points"],high)
    for name in search:
        tried_high+=1
        if score(name) is None:
            continue
        hit=high_cell(replay.cache[name]["phi"],job["points"],high)
        if hit is not None:
            h=hit["high_slot"]
            hit.update(bank_id=int(job["ids"][h]),native_score=float(q[h]),scene_best=float(q.max()))
            high_name,closed=name,hit
            break
    u_name=min(values,key=lambda n:(values[n][1],n)) if values else None
    U=portable_witness(u_name,replay.cache[u_name],values[u_name],old_objective) if u_name is not None else None
    R=portable_witness(high_name,replay.cache[high_name],values[high_name],old_objective,closed) if high_name is not None else None
    return dict(Ureal=U["loss_interval"][1] if U is not None else None,R=R is not None,
                U_witness=U,R_witness=R,high_slots=high.tolist(),hard_edges=hard,
                graded_candidate_count=len(values),attempted_candidates=len(attempted),scope_candidates=len(scope),
                reach_trials=tried_high,per_scene_geometry_positive_veto=False,
                reachable_status="verified" if R is not None else "unresolved_no_guarded_high_contact",
                wide_box=dict(expanded_ulps=WIDEN_ULPS,expanded_wide_lower_proof="replayed_by_independent_lower_verifier",
                              prior_original_box_high_lower=prior["high_lower"],prior_fp32_epsilon=prior["epsilon"]))


def unresolved(job,prior,hard,status):
    return dict(Ureal=None,R=False,U_witness=None,R_witness=None,high_slots=prior["high_slots"],hard_edges=hard,
                attempted_candidates=0,graded_candidate_count=0,scope_candidates=prior["all_nominal_candidates"],
                reach_trials=0,per_scene_geometry_positive_veto=status=="definite_physical_violation",
                reachable_status=status,wide_box={
                    "expanded_ulps":WIDEN_ULPS,"expanded_wide_lower_proof":"replayed_by_independent_lower_verifier",
                    "prior_original_box_high_lower":prior["high_lower"],"prior_fp32_epsilon":prior["epsilon"]})


def initialize(corpus,bank):
    global WORKER
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    setup()
    actor,binding=load_primary()
    WORKER=(actor,binding,corpus,bank)


def scene(payload):
    job,pos,before=payload
    actor,binding,corpus,bank=WORKER
    row=job["row"]
    path=EXECUTABLE/"rows"/filename(row)
    use=before["source_row_sha256"]
    if path.resolve()!=path or sha(path)!=use:
        raise ValueError("The physical readout archive changed after its signed bitwise verification")
    h={k:hashlib.sha256() for k in ("z","mask","aux")}
    obs=observations(corpus,np.array([pos]),h)
    obs_sha={k:v.hexdigest() for k,v in h.items()}
    if obs_sha!=before["observation_sha256"]:
        raise ValueError("The raw BF16/aux input changed since the independently signed prior")
    archive=load_archive(path,job)
    menu=bank[job["ids"]]
    if not np.array_equal(embed(menu),job["points"]):
        raise ValueError("Changed exact frozen 32-D menu coordinates")
    hard={v:select_hard_indices(menu,job["scores"][v]) for v in PROTOCOLS}
    prior={v:before["protocols"][v][KIND] for v in PROTOCOLS}
    error=None
    ranks={"proved":False}
    try:
        replay=SceneReplay(actor,obs,archive)
        ranks=replay.rank
        if not ranks["proved"]:
            error="unresolved_no_nonzero_modular_minor"
    except ReplayUncertain as issue:
        error="unresolved_base_fp32_replay"
        ranks["error"]=str(issue)
    if error is None:
        results={v:objective_witness(job,v,replay,prior[v],hard[v]) for v in PROTOCOLS}
        if replay.definite_bad:
            error="definite_physical_violation"
    if error is not None:
        results={v:unresolved(job,prior[v],hard[v],error) for v in PROTOCOLS}
    return {**{k:job[k] for k in ("row","token","session","pair_id")},
            "source_row_sha256":use,"observation_sha256":obs_sha,"aux_u32":fp32_bits(obs[2].numpy()[0]).tolist(),
            "v0_mps":float(np.clip(obs[2][0,16].item(),0,35)),"rank_certificate":ranks,
            "protocols":results,"scope":"same fixed FP32 prelinear constants, finite real affine readout, exact real integrator",
            "expanded_box_ulps":WIDEN_ULPS,"prior_original_fp32_reported_separately":True}


def group_root(panel,group):
    return ROOT/f"panel-{panel}"/f"group-{group:02d}"


def group_run(args):
    start=monotonic()
    _,path,source=inputs()
    jobs,design=load_design()
    want=paired_panel(jobs,args.panel,args.group,args.groups)
    directory=group_root(args.panel,args.group)
    directory.mkdir(parents=True,exist_ok=True)
    proof=directory/"complete.json"
    result=directory/"rows.jsonl.gz"
    if result.exists() or proof.exists():
        raise FileExistsError(result)
    archive=selected_prior(path,want)
    corpus,pos,identities,corpus_sources=load_corpus(want)
    with np.load(MENU/"BANK.npz",allow_pickle=False) as f:
        bank=f["poses"]
    payload=((j,p,archive[j["row"]]) for j,p in zip(want,pos,strict=True))
    if args.workers==1:
        initialize(corpus,bank)
        results=list(map(scene,payload))
    else:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork"),
                                 initializer=initialize,initargs=(corpus,bank)) as pool:
            results=list(pool.map(scene,payload,chunksize=1))
    write_rows(result,results)
    receipt=dict(status="COMPLETE_KINEMATIC_REAL_UPPER_GROUP",split="TRAIN",panel=args.panel,group=args.group,
                 groups=args.groups,rows=len(want),row_order=[j["row"] for j in want],rows_sha256=sha(result),
                 source=source,source_sha256=code_signature(),original_design=design["sources_sha256"],
                 corpus=corpus_sources,checkpoint_sha256=PRIMARY_SHA,mpmath=mpmath.__version__,interval_dps=INTERVAL_DPS,
                 box_ulps=WIDEN_ULPS,workers=args.workers,wall_s=monotonic()-start,optimizer_calls=0)
    atomic(proof,receipt)
    print(f"{len(want)} real TRAIN upper-witness scenes in {receipt['wall_s']:.3f}s",flush=True)


def counts(rows):
    report={}
    for v in PROTOCOLS:
        cases=[r["protocols"][v] for r in rows]
        archive=[a for c in cases for a in (c["U_witness"],c["R_witness"]) if a is not None]
        states={}
        for c in cases:
            key=c["reachable_status"]
            states[key]=states.get(key,0)+1
        report[v]=dict(Ureal=sum(c["Ureal"] is not None for c in cases),R=sum(c["R"] for c in cases),
                       unresolved_status=states,
                       retained_witnesses_inside_original=sum(w["inside_original_dyadic_box"] for w in archive),
                       retained_witnesses_using_expanded_only=sum(not w["inside_original_dyadic_box"] for w in archive),
                       max_abs_real_vs_fp32_xy_m=max((w["max_abs_real_vs_fp32_pose_xy_m"] for w in archive),default=None),
                       max_abs_real_vs_fp32_phi=max((w["max_abs_real_vs_fp32_phi"] for w in archive),default=None),
                       max_abs_real_vs_fp32_loss_diagnostic=max((w["max_abs_real_vs_fp32_loss_diagnostic"] for w in archive),default=None),
                       min_guarded_high_nonidentical_clearance=min((w["closed_cell"]["least_nonidentical_margin_lower"]
                               for w in archive if w.get("closed_cell",{}).get("least_nonidentical_margin_lower") is not None),default=None),
                       max_physical_row_raw_upper=max((w["physical"]["worst_raw_upper"] for w in archive),default=None))
    return report


def aggregate(args):
    start=monotonic()
    _,_,source=inputs()
    jobs,design=load_design()
    want=paired_panel(jobs,args.panel)
    root=ROOT/f"panel-{args.panel}"
    output=root/"verified.jsonl.gz"
    complete=root/"complete.json"
    if output.exists() or complete.exists():
        raise FileExistsError(output)
    all_rows,refs=[],{}
    for g in range(args.groups):
        folder=group_root(args.panel,g)
        proof=folder/"complete.json"
        rr=read(proof)
        path=folder/"rows.jsonl.gz"
        expected=paired_panel(jobs,args.panel,g,args.groups)
        if ((rr["status"],rr["split"],rr["panel"],rr["groups"],rr["group"],rr["box_ulps"],rr["interval_dps"])!=(
                "COMPLETE_KINEMATIC_REAL_UPPER_GROUP","TRAIN",args.panel,args.groups,g,WIDEN_ULPS,INTERVAL_DPS)
                or rr["row_order"]!=[j["row"] for j in expected] or rr["source"]!=source
                or rr["source_sha256"]!=code_signature() or rr["original_design"]!=design["sources_sha256"]
                or rr["checkpoint_sha256"]!=PRIMARY_SHA or rr["rows_sha256"]!=sha(path)):
            raise ValueError("A complete independent upper group is missing or changed")
        received=list(rows_from(path))
        if len(received)!=len(expected):
            raise ValueError("A group missed registered TRAIN evidence")
        for item,j in zip(received,expected,strict=True):
            if any(item[k]!=j[k] for k in ("row","token","session","pair_id")) or set(item["protocols"])!=set(PROTOCOLS):
                raise ValueError("Changed per-scene upper identity")
            for v,x in item["protocols"].items():
                uu,r=x["U_witness"],x["R_witness"]
                if (x["Ureal"]!=(uu["loss_interval"][1] if uu else None) or bool(r)!=x["R"]
                        or (uu or r) and not item["rank_certificate"]["proved"]
                        or any(not w["inside_expanded_8ulp_box"] or not w["physical"]["physical_projection_verified"]
                               for w in (uu,r) if w is not None)
                        or r is not None and r["high_slot"] not in x["high_slots"]):
                    raise ArithmeticError("An asserted real upper or reachability violates its signed interval structure")
        all_rows.extend(received)
        refs[f"group-{g:02d}/complete.json"]=sha(proof)
    all_rows.sort(key=lambda x:x["row"])
    if [j["row"] for j in all_rows]!=[j["row"] for j in want]:
        raise ValueError("Missing, duplicated or reordered rows across upper groups")
    write_rows(output,all_rows)
    r=dict(status="COMPLETE_KINEMATIC_REAL_UPPER_PANEL",split="TRAIN",panel=args.panel,groups=args.groups,
           contract_sha256=CONTRACT_SHA,rows=len(all_rows),group_complete_sha256=refs,verified_sha256=sha(output),
           rank_proved=sum(x["rank_certificate"]["proved"] for x in all_rows),source=source,source_sha256=code_signature(),
           checkpoint_sha256=PRIMARY_SHA,expanded_box_ulps=WIDEN_ULPS,interval_dps=INTERVAL_DPS,
           protocols=counts(all_rows),wide_box_E_yield="lower verifier computes support on the same widened box",
           optimizer_calls=0,created_utc=datetime.now(timezone.utc).isoformat(),wall_s=monotonic()-start)
    atomic(complete,r)
    print(f"{args.panel} upper witnesses ready: {complete}",flush=True)


def synthetic():
    import copy
    from mpmath import iv, mp
    from kinematic_upper_math import DIRECTIONS, lower, point, verify_rank, upper

    setup()
    p=np.zeros((8,193),dtype=np.float32)
    p[:,46:54]=np.diag(np.array([1.,-2.,.5,2**-12,-2**-24,1.25,-.375,2**-80],dtype=np.float32))
    p[:,-1]=1.
    good=rank_proof(p)
    assert good["proved"] and verify_rank(p,good)
    q=p.copy()
    q[1]=q[0]
    assert not rank_proof(q)["proved"]
    wrong=copy.deepcopy(good)
    wrong["det_mod_p"]+=1
    tamper=copy.deepcopy(good)
    tamper["minor_u32"][0][0]^=1
    for bad in (wrong,tamper):
        try:
            verify_rank(p,bad)
        except (ArithmeticError,ValueError):
            pass
        else:
            raise AssertionError("Tampered prime-field evidence was accepted")
    assert len(DIRECTIONS)==12 and all(a*a+b*b==c*c for a,b,c in DIRECTIONS)
    aux=np.zeros(24,dtype=np.float32)
    aux[16]=5.
    phi,states=integrate(aux,np.zeros((8,2),dtype=np.float32))
    assert all(enclosure(r[0])==[2.5*t,2.5*t] and enclosure(r[1])==[0.,0.]
               for t,r in enumerate(states,1))
    assert box_check(phi,expanded_box()) and projection_check(aux,states)["physical_projection_verified"]
    damaged=list(states)
    damaged[-1]=(states[-1][0]+200,*states[-1][1:])
    assert projection_check(aux,damaged)["definite_violation"]
    rng=np.random.default_rng(270443)
    for j in range(16):
        aux[16]=rng.uniform(-4,42)
        aux[8]=rng.uniform(-1,1)
        phi,states=integrate(aux,rng.normal(size=(8,2)).astype(np.float32)*4)
        assert projection_check(aux,states)["physical_projection_verified"]
        assert box_check(phi,expanded_box())
    geometry=np.zeros((64,32),dtype=np.float64)
    q=np.zeros(64,dtype=np.float64)
    hard=[[0,j] for j in range(1,17)]
    z=list(map(iv.mpf,[0]*32))
    scored=enclosure(regression_loss(z,prepare_objective(geometry,q,hard)))
    mp.dps=90
    exact=mp.log(2)/4
    assert mp.mpf(scored[0])<=exact<=mp.mpf(scored[1])
    geometry[0,0]=-1.
    geometry[1,0]=1.
    winner=high_cell(z,geometry,[2])
    assert winner["high_slot"]==2 and winner["least_nonidentical_margin_lower"]==1. and len(winner["exact_coincident_slots"])==62
    p2=np.array([[-1.]+[0.]*31,[1.]+[0.]*31])
    tie=high_cell(z,p2,[1])
    assert tie and tie["least_nonidentical_margin_lower"]==0.
    receipt=dict(status="PASS_EXACT_RANK_INTERVAL_INTEGRATION_AND_CLOSED_CELL",contract_sha256=CONTRACT_SHA,
                 source_sha256=code_signature(),finite_field_rank_deficiency_retained=True,
                 altered_minor_and_modular_determinant_rejected=True,analytic_constant_speed_verified=True,
                 physical_violation_detected=True,random_integration_cases=16,multi_dimensional_unit_directions=12,
                 exact_ties_and_coincident_sites_verified=True,analytic_regression_interval=scored,interval_dps=INTERVAL_DPS)
    atomic(TASK/"records/kinematic-upper-synthetic.json",receipt)
    print("Synthetic modular rank, analytic and random integration, closed ties and corruption passed",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("run","aggregate","synthetic"):
        a=sub.add_parser(mode)
        if mode!="synthetic":
            a.add_argument("--panel",type=int,choices=(4,512,2048),required=True)
            a.add_argument("--groups",type=int,default=1)
        if mode=="run":
            a.add_argument("--group",type=int,default=0)
            a.add_argument("--workers",type=int,default=1,choices=range(1,33))
    args=p.parse_args()
    if args.mode!="synthetic" and not 1<=args.groups<=args.panel//2:
        p.error("Use a valid group count for intact TRAIN scene pairs")
    {"run":group_run,"aggregate":aggregate,"synthetic":lambda _:synthetic()}[args.mode](args)


if __name__=="__main__":
    main()
