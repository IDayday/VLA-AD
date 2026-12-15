"""Independently replay finite readouts and certify physical smooth-loss witnesses."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from adaptive_metric_data import MENU, PROTOCOLS, embed, load_design
from continuous import ContinuousActor
from continuous_ranking_cell_data import nearest_closed
from features_data import TASK
from features_pack import sha
from smooth_choice_physical import BIAS, FREEZE, load_corpus, observations
from smooth_choice_verify import (CONTRACT as PRIOR_CONTRACT, LOSSES, PHYSICAL, TOLS, Objective,
                                 atomic, obj_upper, physical_cache, select_hard_indices)


ROOT = TASK / "runtime/executable-witness"
PRIOR = TASK / "runtime/smooth-choice-full2048"
CONTRACT = TASK / "research/executable-witness-contract.md"
LOCK = TASK / "records/executable-witness-lock.json"
CONTRACT_SHA = "ad76b257c1e12b4134a54b93807d9993c22ea430ca61ebd74ff42e2909161eca"
PRIMARY_SHA = "0aa2de96bbcbe648d2d94cae8bf43e6c5dadb06fcb49db59e54098f043849fde"
LP_TOL = 1e-5
BOOT = 270947
DRAWS = 5000
LD = np.longdouble
GROUP = np.zeros(32, dtype=int)
FIXED_NAMES = ("base", *(f"constant-{i:02d}" for i in range(len(BIAS))))
FIELDS = {"row", "pair_id", "token", "session", "names", "weights", "bias", "poses",
          "right_inverse_residual", "singular_values", "optim_iters"}
METRICS = ("E", "R", "E_and_R", "compatible", "unresolved", "old32_excluded",
           "family_excluded", "family_new_excluded", "new_E_and_R_without_old32_exclusion")


def read(path):
    return json.loads(path.read_bytes())


def iter_rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def save_rows(path, data):
    temporary = path.with_name(f".{path.name}-{uuid4().hex}")
    try:
        with gzip.open(temporary, "xt", compresslevel=3) as stream:
            for r in data:
                stream.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def signatures():
    sources = ("executable_witness_verify.py", "adaptive_metric_data.py", "smooth_choice_verify.py",
               "smooth_choice_physical.py", "continuous_ranking_cell_data.py", "continuous.py",
               "direct_actor.py", "action_head.py", "features_data.py")
    return {f"src/{name}": sha(TASK / "src" / name) for name in sources}


def locked():
    binding = read(LOCK)
    if binding["contract_sha256"] != CONTRACT_SHA or sha(CONTRACT) != CONTRACT_SHA:
        raise ValueError("The executable witness contract changed")
    prior = PRIOR / "summary-verified.json"
    if sha(prior) != binding["earlier_complete_sha256"]:
        raise ValueError("The earlier independently signed complete audit changed")
    return binding, sha(LOCK)


def filename(row):
    return f"row-{int(row):05d}.npz"


def group_path(panel, group):
    return ROOT / f"panel-{panel}" / f"group-{group:02d}"


def paired_panel(jobs, limit, group=0, groups=1):
    pairs = defaultdict(list)
    for item in jobs:
        pairs[item["pair_id"]].append(item)
    if len(pairs) != 1024 or any(len(v) != 2 for v in pairs.values()):
        raise ValueError("Expected all 1,024 complete original TRAIN pairs")
    ordered = sorted(pairs)
    choice = {4: [ordered[0], ordered[-1]], 512: ordered[::4], 2048: ordered}[limit]
    if not 0 <= group < groups <= len(choice):
        raise ValueError("Empty or invalid panel shard")
    membership = set(choice[group::groups])
    return [j for j in jobs if j["pair_id"] in membership]


def check_solve(group_dir, group, groups, panel, selected):
    path = group_dir / "solve.json"
    solve = read(path)
    if (solve["panel"], solve["group"], solve["groups"], solve["contract_sha256"]) != (panel, group, groups, CONTRACT_SHA):
        raise ValueError("Solve receipt belongs to a different registered group")
    if solve.get("checkpoint_sha256", PRIMARY_SHA) != PRIMARY_SHA:
        raise ValueError("Wrong checkpoint claimed by the producer")
    names = {filename(x["row"]) for x in selected}
    if not isinstance(solve["rows"], dict) or names != set(solve["rows"]):
        raise ValueError("Solve receipt is missing or duplicating a registered row")
    for name, signature in solve["rows"].items():
        source = ROOT / "rows" / name
        if source.resolve() != source or sha(source) != signature:
            raise ValueError(f"Altered sealed readout input: {name}")
    return solve, sha(path)


def signed_priors(jobs, selected, design, binding):
    summary = read(PRIOR / "summary-verified.json")
    if (summary["status"], summary["population"], summary["scenes"], summary["proofs"],
            summary["optimizer_calls"], summary["contract_sha256"]) != (
            "SMOOTH_TRAJECTORY_BOUND_AUDIT_COMPLETE", "TRAIN", 2048, 12288, 0, sha(PRIOR_CONTRACT)):
        raise ValueError("Expected the prior complete independent TRAIN audit")
    old, names, physical_hash, receipt_hash = physical_cache(PHYSICAL, jobs)
    if physical_hash != summary["physical_sha256"] or len(old) != 2048:
        raise ValueError("The prior 32-witness deck changed")
    wanted = {j["row"] for j in selected}
    all_prior_rows, records = set(), {}
    signatures_by_shard = summary["shard_verification_sha256"]
    if set(signatures_by_shard) != {f"shard-{i:03d}-verified.json" for i in range(16)}:
        raise ValueError("Prior complete proof shard roster changed")
    for name, signature in sorted(signatures_by_shard.items()):
        marker = PRIOR / name
        m = read(marker)
        orig = marker.with_name(name.replace("-verified", ""))
        meta = read(orig)
        ids = set(meta["rows"])
        if (sha(marker) != signature or m["metadata_sha256"] != sha(orig)
                or m["status"] != "PASS_INDEPENDENT_SMOOTH_PROOF_AUDIT" or m["optimizer_calls"] != 0
                or m["scene_design"] != design["sources_sha256"] or m["source_sha256"] != sha(Path(__file__).with_name("smooth_choice_verify.py"))
                or m["physical_witness_sha256"] != physical_hash or m["physical_receipt_sha256"] != receipt_hash
                or m["panel_scenes"] != 2048 or m["proof_count"] != len(ids)*6 or len(ids) != len(meta["rows"])
                or ids & all_prior_rows):
            raise ValueError("A prior independently signed shard no longer matches its source")
        all_prior_rows.update(ids)
        if not ids & wanted:
            continue
        data = marker.with_suffix(".jsonl.gz")
        if sha(data) != m["verified_sha256"]:
            raise ValueError("Altered prior verified lower bounds")
        seen = set()
        for r in iter_rows(data):
            key = r["row"], r["protocol"], r["loss"]
            if key in seen or key[0] not in ids or key[1] not in PROTOCOLS or key[2] not in LOSSES:
                raise ValueError("Unexpected prior proof identity")
            seen.add(key)
            if key[0] in wanted:
                records[key] = r
        if len(seen) != m["proof_count"]:
            raise ValueError("Missing prior proof")
    if all_prior_rows != {j["row"] for j in jobs} or len(records) != len(selected)*6:
        raise ValueError("The prior proof is incomplete for the exact TRAIN selection")
    return records, {r:old[r] for r in wanted}, names, {
        "signed_summary_sha256":binding["earlier_complete_sha256"], "prior_witness_sha256":physical_hash,
        "prior_witness_receipt_sha256":receipt_hash, "signed_shard_receipts_sha256":signatures_by_shard}


def load_primary():
    manifest = FREEZE / "models.json"
    selection = FREEZE / "selection.json"
    frozen = read(selection)
    sig = sha(manifest)
    if (frozen["primary_name"], frozen["models_sha256"]) != ("primary-s2", sig):
        raise ValueError("The immutable primary changed")
    for name in ("src/continuous.py", "src/direct_actor.py"):
        if sha(TASK / name) != frozen["source_code"][name]:
            raise ValueError(f"Changed frozen actor source: {name}")
    settings, = (model for model in read(manifest) if model["name"] == "primary-s2")
    path = FREEZE / "primary-s2.pt"
    if Path(settings["checkpoint"]) != path or settings["sha256"] != PRIMARY_SHA or sha(path) != PRIMARY_SHA:
        raise ValueError("The exact primary-s2 checkpoint SHA is required")
    state = torch.load(path, map_location="cpu", weights_only=True)
    spec = state["spec"]
    if (state["architecture"] != "continuous_actor" or spec != settings["spec"]
            or spec != {"width":192, "depth":2, "input_width":1536, "ego_only":False}):
        raise ValueError("The frozen continuous actor architecture changed")
    actor=ContinuousActor(**spec).float().cpu().eval()
    actor.load_state_dict(state["state_dict"], strict=True)
    return actor, {"weights_sha256":PRIMARY_SHA, "selection_sha256":sha(selection), "manifest_sha256":sig, "spec":spec}


def same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype == np.dtype("float32") and np.array_equal(
        np.ascontiguousarray(a).view(np.uint32), np.ascontiguousarray(b).view(np.uint32))


def require_same_bits(a, b, role):
    if not same_bits(a,b):
        delta = float(np.max(abs(a.astype(np.float64)-b.astype(np.float64)))) if a.shape == b.shape else None
        raise ValueError(f"Real FP32 replay mismatch for {role}; max_abs_delta={delta}")


def load_archive(path, job):
    with np.load(path, allow_pickle=False) as bundle:
        if len(bundle.files) != len(FIELDS) or set(bundle.files) != FIELDS:
            raise ValueError("Wrong witnessed NPZ field set")
        a = {k:bundle[k] for k in FIELDS}
    for field, kind in (("row","iu"), ("pair_id","iu"), ("token","U"), ("session","U")):
        x = a[field]
        if x.shape != () or x.dtype.kind not in kind or x.item() != job[field]:
            raise ValueError(f"Changed scalar TRAIN row identity: {field}")
    names = a["names"]
    n=len(names)
    if names.shape != (n,) or names.dtype.kind != "U" or len(set(names)) != n:
        raise ValueError("Witness names must be distinct Unicode identifiers")
    for field, shape in (("weights",(n,2,192)),("bias",(n,2)),("poses",(n,8,3))):
        if a[field].shape != shape or a[field].dtype != np.float32 or not np.isfinite(a[field]).all():
            raise ValueError(f"Malformed finite FP32 archive member: {field}")
    r,s,it=a["right_inverse_residual"],a["singular_values"],a["optim_iters"]
    if (r.shape!=() or r.dtype!=np.float64 or not np.isfinite(r) or not 0<=r<=1e-7
            or s.shape!=(8,) or s.dtype!=np.float64 or not np.isfinite(s).all() or (s<=0).any()
            or it.shape!=(n,) or it.dtype.kind not in "iu" or (it>80).any() or (it<0).any()):
        raise ValueError("Malformed rank diagnostic or iteration budget")
    return a


def target_slots(points, q, ids, base_phi):
    high = np.flatnonzero(q >= q.max()-.05)
    d2 = np.square(points[high]-base_phi).sum(axis=1)
    chosen = high[np.lexsort((ids[high], d2))]
    max_score = np.flatnonzero(q==q.max())
    winner = max_score[ids[max_score].argmin()]
    return list(dict.fromkeys(map(int, [*chosen[:3], chosen[-1], winner])))


def expectation(job, base):
    vslots = {v:target_slots(job["points"],job["scores"][v],job["ids"],embed(base[None])[0])
              for v in PROTOCOLS}
    names = set(FIXED_NAMES)
    for v in PROTOCOLS:
        names.update(f"{v}-{k}-start{i}" for k in LOSSES for i in range(6))
        names.update(f"{v}-high{j:02d}-start{i}" for j in vslots[v] for i in range(2))
    return names,vslots


@torch.inference_mode()
def prefix(actor, obs):
    final = actor.control[-1][-1]
    seen=[]
    hook=final.register_forward_pre_hook(lambda _, args:seen.append(args[0].detach().numpy().copy()))
    try:
        base = actor(*obs).detach().numpy()[0].copy()
    finally:
        hook.remove()
    if len(seen)!=1 or seen[0].shape!=(1,8,192) or seen[0].dtype!=np.float32:
        raise ValueError("Expected the actual eight FP32 token features immediately before the final Linear")
    matrix=np.column_stack((seen[0][0].astype(np.float64),np.ones(8)))
    u,s,vh=np.linalg.svd(matrix,full_matrices=False)
    if s[-1] <= max(matrix.shape)*np.finfo(np.float64).eps*s[0]:
        raise ArithmeticError("The real frozen prefix lacks a full-row-rank augmented readout")
    inverse = (vh.T/s) @ u.T
    residual=float(np.linalg.norm(matrix@inverse-np.eye(8),ord=np.inf))
    return base,matrix,s,residual,vh


def verify_form(weights,bias,matrix,basis):
    coeff=np.column_stack((weights,bias)).astype(np.float64)
    projected=(coeff@basis.T)@basis
    magnitude=max(1.,float(abs(coeff).max()))
    error=float(abs(projected-coeff).max())
    if error>3e-7*magnitude:
        raise ValueError("An optimized head moved off the captured FP32 right-inverse row space")
    amplitude=abs(matrix)@abs(coeff).T
    cast_guard=4*np.finfo(np.float32).eps*amplitude+1e-6
    inferred=matrix@coeff.T
    if np.any(abs(inferred)>5.+cast_guard):
        raise ValueError("An optimized readout cannot derive from logits inside the registered search bound")
    return error,float(abs(inferred).max())


@torch.inference_mode()
def replay_weights(actor,obs,archive,job):
    head=actor.control[-1][-1]
    original_w = head.weight.detach().numpy().copy()
    original_b = head.bias.detach().numpy().copy()
    base,aug,spectrum,residual,basis=prefix(actor,obs)
    names=archive["names"].tolist()
    expected,vslots=expectation(job,base)
    if set(names)!=expected or len(names)!=len(expected):
        raise ValueError(f"Missing, duplicated or unregistered starts: {sorted(expected^set(names))}")
    if (not np.allclose(archive["singular_values"],spectrum,rtol=3e-10,atol=1e-12)
            or abs(float(archive["right_inverse_residual"])-residual)>2e-10 or residual>1e-7):
        raise ValueError("The independently recomputed captured-prefix rank or right-inverse diagnostic changed")
    real=[]
    rowspace_max, logits_max = 0., 0.
    fixed_bias=dict(zip(FIXED_NAMES[1:],np.asarray(BIAS,dtype=np.float32),strict=True))
    try:
        for i,name in enumerate(names):
            weight,bias=archive["weights"][i],archive["bias"][i]
            if name=="base":
                require_same_bits(weight,original_w,"frozen base weight")
                require_same_bits(bias,original_b,"frozen base bias")
            elif name in fixed_bias:
                require_same_bits(weight,np.zeros_like(original_w),name+" zero weight")
                require_same_bits(bias,fixed_bias[name],name+" registered bias")
            else:
                err,value=verify_form(weight,bias,aug,basis)
                rowspace_max=max(rowspace_max,err)
                logits_max=max(logits_max,value)
            if name in FIXED_NAMES and archive["optim_iters"][i]!=0:
                raise ValueError(f"Nonzero optimizer iteration for {name}")
            head.weight.copy_(torch.from_numpy(weight))
            head.bias.copy_(torch.from_numpy(bias))
            pose=actor(*obs).detach().numpy()[0].copy()
            require_same_bits(pose,archive["poses"][i],f"{job['token']} {name}")
            real.append(pose)
    finally:
        head.weight.copy_(torch.from_numpy(original_w))
        head.bias.copy_(torch.from_numpy(original_b))
    return np.stack(real),vslots,{"audited_poses":len(real),"all_poses_bit_exact":True,
            "independent_singular_values":spectrum.tolist(),"independent_right_inverse_residual":residual,
            "stored_right_inverse_residual":float(archive["right_inverse_residual"]),
            "max_abs_right_inverse_gauge_residual":rowspace_max,"max_abs_reconstructed_search_logits":logits_max}


def outward_upper(raw):
    y = np.nextafter(float(obj_upper(LD(raw))), np.inf)
    if not np.isfinite(y):
        raise ArithmeticError("A fresh independently evaluated upper bound is not finite")
    return float(y)


def maybe_min(*values):
    return min((v for v in values if v is not None),default=None)


def assess(lh,lb,u,uh,old_u,old_flags,eps):
    tolerance = LD(str(eps))
    excludes = lambda upper: upper is not None and bool(LD(lh)>LD(upper)+tolerance)
    e = excludes(u)
    r = uh is not None
    compatible = r and LD(uh)<=LD(lb)+tolerance
    old = bool(old_flags[str(eps)])
    family = excludes(maybe_min(old_u,u))
    if (compatible and e) or ((e or old) and not family):
        raise ArithmeticError("The independent paired bounds are inconsistent")
    return dict(E=e,R=r,E_and_R=e and r,compatible=bool(compatible),unresolved=not (e or compatible),
                old32_excluded=old,family_excluded=family,family_new_excluded=family and not old,
                new_E_and_R_without_old32_exclusion=e and r and not old)


def objective_row(job, menu, version, kind, prior, new_names, phi, inside, nearest, targets, old_poses):
    if any(prior[k]!=job[k] for k in ("row","token","session","pair_id")) or (prior["protocol"],prior["loss"])!=(version,kind):
        raise ValueError("A signed objective record does not match the actual TRAIN scene")
    points,q=job["points"],job["scores"][version]
    selected=select_hard_indices(menu,q) if kind!="all_edge_softplus" else []
    high=np.flatnonzero(q>=q.max()-.05).tolist()
    if (selected!=prior["hard_edges"] or high!=prior["high_slots"] or sorted(high)!=prior["high_cells_covered"]
            or prior["missing_high_cells"] or not prior["all_high_cells_verified"]):
        raise ValueError("Re-derived high-band or hard-edge identity differs from the complete signed proof")
    obj=Objective(points,q,kind,selected)
    lh,lb = prior["high_loss_lower"],prior["global"]["lower"]
    if not 0<=lb<=lh or not np.isfinite(lh):
        raise ValueError("The independently signed lower bounds are inconsistent")
    named=set(FIXED_NAMES)
    named.update(f"{version}-{kind}-start{i}" for i in range(6))
    named.update(f"{version}-high{j:02d}-start{i}" for j in targets[version] for i in range(2))
    used=[i for i,name in enumerate(new_names) if name in named]
    if len(used)!=len(named):
        raise ValueError("Unexpected objective exposure; unregistered trajectories cannot enter an upper bound")
    eligible=[i for i in used if inside[i]]
    scores=obj.fn(phi[eligible])
    fresh={i:outward_upper(x) for i,x in zip(eligible,scores,strict=True)}
    near_high=set(high)
    high_members=[i for i in fresh if near_high.intersection(nearest[i])]
    u=min(fresh.values(),default=None)
    uh=min((fresh[i] for i in high_members),default=None)
    old_phi=embed(old_poses)
    old_candidates=[z for z in old_phi if obj.box_feasible(z)]
    old_values=obj.fn(np.asarray(old_candidates).reshape(-1,32))
    old_u=min((outward_upper(v) for v in old_values),default=None)
    signed_old=prior["best_physical_in_box_upper"]
    if ((old_u is None)!=(signed_old is None)
            or old_u is not None and abs(old_u-signed_old)>2e-9*(1+abs(old_u))):
        raise ValueError("The earlier deck's signed bound does not match independent replay")
    if (u is not None and LD(lb)>LD(u)) or (uh is not None and LD(lh)>LD(uh)):
        raise ArithmeticError("A replayed feasible upper contradicts a signed lower bound")
    old_flags={str(e):prior["statuses"][str(e)]["physical_inside_box"]=="excluded" for e in TOLS}
    best_u=min(fresh,key=lambda i:(fresh[i],new_names[i])) if fresh else None
    best_uh=min(high_members,key=lambda i:(fresh[i],new_names[i])) if high_members else None
    return {"global_lower":lb,"high_lower":lh,"new_upper":u,"new_high_upper":uh,"old32_upper":old_u,
            "signed_old32_upper":signed_old,"family_upper":maybe_min(signed_old,u),
            "new_upper_witness":new_names[best_u] if best_u is not None else None,
            "new_high_upper_witness":new_names[best_uh] if best_uh is not None else None,
            "all_nominal_candidates":len(used),"in_box_nominal_candidates":len(eligible),
            "reachable_high_witness_names":[new_names[i] for i in high_members],
            "closed_high_low_tie_witness_names":[new_names[i] for i in high_members if set(nearest[i])-near_high],
            "high_slots":high,"target_slots":targets[version],
            "objective_upper_by_witness":{new_names[i]:fresh[i] for i in fresh},
            "epsilon":{str(e):assess(lh,lb,u,uh,signed_old,old_flags,e) for e in TOLS}}


def configure():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")


def require_expansion_gate(panel):
    if panel!=2048:
        return None
    path=ROOT/"panel-512"/"summary-verified.json"
    r=read(path)
    if (r["status"]!="COMPLETE_INDEPENDENT_EXECUTABLE_WITNESS_AUDIT" or
            (r["panel"],r["contract_sha256"],r["source_sha256"])!=(512,CONTRACT_SHA,signatures()) or
            r["expansion_gate"]["passed"] is not True):
        raise PermissionError("Full 2,048 verification requires the signed successful 512 expansion gate")
    return sha(path)


def verify(args):
    start=monotonic()
    configure()
    binding, lock_sha = locked()
    expansion=require_expansion_gate(args.panel)
    jobs, design=load_design()
    selected=paired_panel(jobs,args.panel,args.group,args.groups)
    directory=group_path(args.panel,args.group)
    solve,solve_sha=check_solve(directory,args.group,args.groups,args.panel,selected)
    terminal=directory/"verified.json"
    result_file=directory/"verified.jsonl.gz"
    if terminal.exists() or result_file.exists():
        raise FileExistsError(terminal)
    priors,old,old_names,old_provenance=signed_priors(jobs,selected,design,binding)
    if len(old_names)!=32 or old_names.count("primary-s2")!=1:
        raise ValueError("The signed archived deck must contain the old 32 heads")
    actor, network=load_primary()
    corpus, positions, obs_identity, corpus_sources=load_corpus(selected)
    with np.load(MENU/"BANK.npz",allow_pickle=False) as file:
        bank=file["poses"]
    results=[]
    for ix,(job,pos,identity) in enumerate(zip(selected,positions,obs_identity,strict=True)):
        row=job["row"]
        story={key:hashlib.sha256() for key in ("z","mask","aux")}
        obs=observations(corpus,np.asarray([pos]),story)
        archive=load_archive(ROOT/"rows"/filename(row),job)
        replayed,targets,diag=replay_weights(actor,obs,archive,job)
        phi=embed(replayed)
        reference=Objective(job["points"],job["scores"]["v1"],"all_edge_softplus",[])
        inside=[bool(reference.box_feasible(z)) for z in phi]
        nearest=[nearest_closed(job["points"],z,[1],GROUP) if flag else [] for z,flag in zip(phi,inside,strict=True)]
        if any(flag and not slots for flag,slots in zip(inside,nearest,strict=True)):
            raise ArithmeticError("A valid physical output has no verified nearest finite command")
        menu=bank[job["ids"]]
        if not np.array_equal(embed(menu),job["points"]):
            raise ValueError("Reconstructed original ordered menu/metric mismatch")
        names=archive["names"].tolist()
        protocols={version:{kind:objective_row(job,menu,version,kind,priors[row,version,kind],names,
                                               phi,inside,nearest,targets,old[row])
                            for kind in LOSSES} for version in PROTOCOLS}
        results.append({**identity,"source_row_sha256":solve["rows"][filename(row)],
                        "observation_sha256":{k:v.hexdigest() for k,v in story.items()},"execution":diag,
                        "witness_geometry":{name:{"in_box":flag,"nearest_closed":slots} for name,flag,slots in
                                            zip(names,inside,nearest,strict=True)},"protocols":protocols})
        if (ix+1)%32==0:
            print(f"Replayed {ix+1}/{len(selected)} real single-observation scenes",flush=True)
    save_rows(result_file,results)
    receipt={"status":"PASS_EXECUTABLE_WITNESS_INDEPENDENT_REPLAY","panel":args.panel,
             "group":args.group,"groups":args.groups,"contract_sha256":CONTRACT_SHA,"contract_lock_sha256":lock_sha,
             "passed_512_gate_summary_sha256":expansion,"source_sha256":signatures(),"prior":old_provenance,
             "design_sources_sha256":design["sources_sha256"],"actor":network,"corpus":corpus_sources,
             "solve_sha256":solve_sha,"rows":solve["rows"],"verified_sha256":sha(result_file),
             "verified_scenes":len(results),"bitwise_poses":sum(r["execution"]["audited_poses"] for r in results),
             "device":"cpu","torch":str(torch.__version__),"torch_threads":torch.get_num_threads(),
             "longdouble_mantissa_bits":int(np.finfo(LD).nmant+1),"optimizer_calls":0,
             "wall_s":monotonic()-start}
    atomic(terminal,receipt)
    print(f"Independently replayed {len(results)} real TRAIN scenes and {receipt['bitwise_poses']} bitwise trajectories in {receipt['wall_s']:.3f}s",flush=True)


def stat(values, labels, draws, mask=None):
    nlogs=draws.shape[1]
    values=np.asarray(values,dtype=bool)
    mask=np.ones(len(values),dtype=bool) if mask is None else np.asarray(mask,dtype=bool)
    base=np.bincount(labels,weights=mask,minlength=nlogs)
    numer=np.bincount(labels,weights=(values&mask),minlength=nlogs)
    denom=draws@base
    outcome=(draws@numer)[denom>0]/denom[denom>0]
    count=int(numer.sum())
    total=int(base.sum())
    return {"count":count,"denominator":total,"rate":count/total if total else None,
            "recordings_with_positive":int((numer>0).sum()),
            "recording_cluster_ci95":np.quantile(outcome,[.025,.975]).tolist() if len(outcome) else None}


def summarize(records,panel):
    sessions,coded=np.unique([row["session"] for row in records],return_inverse=True)
    group_draws=np.random.default_rng(BOOT).multinomial(len(sessions),np.full(len(sessions),1/len(sessions)),size=DRAWS)
    protocols={}
    for v in PROTOCOLS:
        all_losses={}
        for loss in LOSSES:
            by_epsilon={}
            for epsilon in TOLS:
                live=[r["protocols"][v][loss]["epsilon"][str(epsilon)] for r in records]
                controls=[d["old32_excluded"] for d in live]
                report={field:stat([r[field] for r in live],coded,group_draws) for field in METRICS}
                report["E_and_R_conditional_on_old32_not_excluded"]=stat([r["E_and_R"] for r in live],coded,group_draws,
                                                                         mask=np.logical_not(controls))
                by_epsilon[str(epsilon)]=report
            all_losses[loss]=by_epsilon
        protocols[v]=all_losses
    additions={v:protocols[v]["hard16_regression"][str(LP_TOL)]["new_E_and_R_without_old32_exclusion"]["count"]
               for v in PROTOCOLS}
    gate=dict(main_epsilon=LP_TOL,loss="hard16_regression",threshold=5,count_by_protocol=additions,
              passed=max(additions.values())>=5 if panel==512 else None)
    return protocols,gate,len(sessions)


def aggregate(args):
    start=monotonic()
    binding,lock_sha=locked()
    expansion=require_expansion_gate(args.panel)
    jobs, design=load_design()
    needed=paired_panel(jobs,args.panel)
    scene_index={j["row"]:j for j in needed}
    out=ROOT/f"panel-{args.panel}"
    complete=out/"summary-verified.json"
    table=out/"per-scene-verified.jsonl.gz"
    if complete.exists() or table.exists():
        raise FileExistsError(complete)
    receipts, records, measured=set(),[],{}
    sig=signatures()
    for group in range(args.groups):
        directory=group_path(args.panel,group)
        selected=paired_panel(jobs,args.panel,group,args.groups)
        path=directory/"verified.json"
        receipt=read(path)
        data=directory/"verified.jsonl.gz"
        solve,solve_sha=check_solve(directory,group,args.groups,args.panel,selected)
        if (receipt["status"]!="PASS_EXECUTABLE_WITNESS_INDEPENDENT_REPLAY" or
                (receipt["panel"],receipt["group"],receipt["groups"],receipt["contract_sha256"],receipt["contract_lock_sha256"]) !=
                (args.panel,group,args.groups,CONTRACT_SHA,lock_sha) or
                receipt["source_sha256"]!=sig or receipt["passed_512_gate_summary_sha256"]!=expansion
                or receipt["prior"]["signed_summary_sha256"]!=binding["earlier_complete_sha256"]
                or receipt["design_sources_sha256"]!=design["sources_sha256"]
                or receipt["actor"]["weights_sha256"]!=PRIMARY_SHA or receipt["optimizer_calls"]!=0
                or (receipt["device"],receipt["torch_threads"])!=("cpu",1)
                or receipt["rows"]!=solve["rows"] or receipt["solve_sha256"]!=solve_sha
                or receipt["verified_sha256"]!=sha(data) or receipt["verified_scenes"]!=len(selected)):
            raise ValueError("A required independent witness group has an invalid binding")
        if receipts and receipt["prior"]!=reference_prior:
            raise ValueError("Group uses a different complete earlier proof")
        reference_prior=receipt["prior"]
        receipts.add(path)
        achieved=[]
        for r in iter_rows(data):
            job=scene_index.get(r["row"])
            if (job is None or any(r[k]!=job[k] for k in ("token","session","pair_id"))
                    or solve["rows"].get(filename(r["row"]))!=r["source_row_sha256"]
                    or not r["execution"]["all_poses_bit_exact"] or set(r["protocols"])!=set(PROTOCOLS)
                    or any(set(x)!=set(LOSSES) for x in r["protocols"].values())):
                raise ValueError("Invalid independently replayed TRAIN row identity")
            achieved.append(r)
        if [r["row"] for r in achieved]!=[r["row"] for r in selected]:
            raise ValueError("Missing, altered or duplicate verified group row")
        if sum(r["execution"]["audited_poses"] for r in achieved)!=receipt["bitwise_poses"]:
            raise ValueError("Changed replayed trajectory count")
        records.extend(achieved)
        measured[str(path.relative_to(out))]=sha(path)
    records.sort(key=lambda r:r["row"])
    if [r["row"] for r in records]!=[j["row"] for j in needed] or len(records)!=args.panel:
        raise ValueError("Result does not exactly cover the registered paired panel")
    protocols,gate,sessions=summarize(records,args.panel)
    save_rows(table,records)
    summary=dict(status="COMPLETE_INDEPENDENT_EXECUTABLE_WITNESS_AUDIT",split="TRAIN",panel=args.panel,
                 groups=args.groups,source_recordings=sessions,source_pairs=len({r["pair_id"] for r in records}),
                 source_sha256=sig,contract_sha256=CONTRACT_SHA,contract_lock_sha256=lock_sha,
                 design_sources_sha256=design["sources_sha256"],prior=reference_prior,
                 passed_512_gate_summary_sha256=expansion,group_receipts_sha256=measured,per_scene_sha256=sha(table),
                 checkpoint_sha256=PRIMARY_SHA,protocols=protocols,epsilon=list(TOLS),expansion_gate=gate,
                 bootstrap_seed=BOOT,bootstrap_draws=DRAWS,bitwise_poses=sum(r["execution"]["audited_poses"] for r in records),
                 optimizer_calls=0,wall_s=monotonic()-start)
    atomic(complete,summary)
    print(f"Verified {args.panel} paired TRAIN scenes. Expansion gate {gate['passed']} and additions {gate['count_by_protocol']}",flush=True)


def synthetic():
    configure()
    locked()
    actor,_=load_primary()
    obs=(torch.zeros((1,64,1536),dtype=torch.float32),torch.ones((1,64),dtype=torch.bool),
         torch.zeros((1,24),dtype=torch.float32))
    obs[2][0,16] = 5.
    base, aug, singular, residual, basis=prefix(actor,obs)
    head=actor.control[-1][-1]
    coefficients=(basis.T@np.arange(16,dtype=np.float64).reshape(8,2)/100.).T.astype(np.float32)
    w,b=coefficients[:,:192].copy(),coefficients[:,192].copy()
    verify_form(w,b,aug,basis)
    pole = np.zeros(193)
    pole[0]=1.
    pole -= (pole@basis.T)@basis
    assert np.max(abs(aug@pole))<1e-12
    forged=coefficients.copy()
    forged[0] += pole.astype(np.float32)
    spoiled=base.copy()
    spoiled[0,0]=np.nextafter(spoiled[0,0],np.float32(np.inf))
    original=head.weight.detach().numpy().copy()
    wrong=original.copy()
    wrong[0,0]=np.nextafter(wrong[0,0],np.float32(np.inf))
    for check in (lambda:verify_form(forged[:,:192],forged[:,192],aug,basis),
                  lambda:require_same_bits(base,spoiled,"synthetic altered pose"),
                  lambda:require_same_bits(original,wrong,"synthetic altered archived base weights")):
        try:
            check()
        except ValueError:
            continue
        raise AssertionError("A fabricated readout, pose or frozen weight was accepted")
    p=np.zeros((3,32),dtype=np.float64)
    p[2,0]=1.
    assert nearest_closed(p,p[0],[1],GROUP)==[0,1]
    none={str(e):False for e in TOLS}
    assert assess(.2,0.,.1,.3,.15,none,LP_TOL)["new_E_and_R_without_old32_exclusion"]
    assert assess(.001,0.,0.,None,.1,none,LP_TOL)["E"]
    assert assess(0.,0.,0.,0.,0.,none,LP_TOL)["compatible"]
    assert assess(.2,.001,.199999,None,.3,none,LP_TOL)["unresolved"]
    atomic(TASK/"records/executable-witness-verifier-synthetic.json",
           {"status":"PASS","contract_sha256":CONTRACT_SHA,"source_sha256":signatures(),
            "wrong_frozen_weights_rejected":True,"one_ulp_pose_tampering_rejected":True,
            "nullspace_weight_tampering_rejected":True,"all_closed_ties_preserved":True,
            "exclusion_reachability_compatibility_unresolved_checked":True,
            "independent_singular_values":singular.tolist(),"right_inverse_residual":residual,
            "real_source_scenes_read":0})
    print("Synthetic frozen weight, nullspace, trajectory, closed tie and verdict checks passed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    command=p.add_subparsers(dest="mode",required=True)
    for mode in ("verify","aggregate","synthetic"):
        sub=command.add_parser(mode)
        if mode!="synthetic":
            sub.add_argument("--panel",type=int,choices=(4,512,2048),required=True)
            sub.add_argument("--groups",type=int,default=1)
        if mode=="verify":
            sub.add_argument("--group",type=int,default=0)
    args=p.parse_args()
    if np.finfo(LD).nmant<=np.finfo(np.float64).nmant:
        raise RuntimeError("The independent verifier requires extended precision")
    if args.mode!="synthetic" and not 1<=args.groups<=args.panel//2:
        p.error("Invalid group count for intact pairs")
    {"verify":verify,"aggregate":aggregate,"synthetic":lambda _:synthetic()}[args.mode](args)
