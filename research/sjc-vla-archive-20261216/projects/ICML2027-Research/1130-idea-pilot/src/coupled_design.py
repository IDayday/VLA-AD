"""Fit the feedback design on source drives, then audit sparse-label policy comparisons."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from coupled_models import fit_models
from feedback_data import (Bank, OUT, TASK, context_features, load_archive, save_arrays,
                           save_json, session_roles)
from feedback_sampling import designs, exact_evaluation


def archive_inputs(split, use_geometry):
    data = load_archive(split)
    if use_geometry:
        from risk_geometry import load_risk
        token, geometry, _ = load_risk(split)
        if not np.array_equal(token.astype("S16"),data.token):
            raise ValueError("Geometry/candidate order differs")
        data.geometry = geometry
    return data


def stable_roles(bank):
    roles = session_roles(bank.session)
    for role in np.unique(roles):
        mask = roles == role
        print(role, int(mask.sum()), "scenes", len(set(bank.session[mask])), "drives", flush=True)
    return roles


def base_fields(bank):
    arms = bank.score.mean(axis=-1)
    return {"token":bank.token, "session":bank.session, "features":bank.context,
            "arms":arms, "delta":arms[:,0]-arms[:,1]}


def bootstrap(session, arrays, seed=82837, repetitions=2000):
    unique, cluster = np.unique(session, return_inverse=True)
    n = len(unique)
    sizes = np.bincount(cluster)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1/n), size=repetitions)
    totals = weights @ sizes
    out = {}
    for name, values in arrays.items():
        sums = np.bincount(cluster, weights=values)
        replicates = (weights @ sums) / totals
        out[name] = {"mean":float(values.mean()),
                     "ci95":np.quantile(replicates, [0.025,0.975]).tolist()}
    return out


def summarize(bank, record, reference, target):
    methods = sorted(k[4:] for k in record if k.startswith("mse_"))
    means = {}
    for name in methods:
        means[name] = {field:float(record[field+"_"+name].mean())
                       for field in ("mse","ref_mse","mae","value","regret")}
        means[name]["rmse"] = float(np.sqrt(means[name]["mse"]))
        means[name]["ref_rmse"] = float(np.sqrt(means[name]["ref_mse"]))
    strong = ["independent","same_seed","independent_cv","proxy_rank","geom_active",
              "risk_rank","marginal_is","covariance_ot","joint_uniform"]
    diffs = {"joint_mse_minus_"+b:record["mse_joint"]-record["mse_"+b] for b in strong}
    diffs.update({"joint_value_minus_"+b:record["value_joint"]-record["value_"+b] for b in strong})
    proxy_choice = np.where(record["proxy_delta"]>0,reference[:,0],reference[:,1])
    diffs["joint_value_minus_zero_label_proxy"] = record["value_joint"] - proxy_choice
    result = {"target":target, "unit":"PDMS points, official unit score multiplied by 100",
              "scenes":len(bank),"drives":len(set(bank.session)),
              "candidates_per_head":bank.score.shape[-1],
              "reference_arm_means":reference.mean(0).tolist(),
              "independent_reference":bool(np.any(reference!=bank.score.mean(axis=-1))),
              "oracle_reference_value":float(reference.max(-1).mean()),
              "zero_label_proxy_value":float(proxy_choice.mean()),
              "methods":means, "session_bootstrap":bootstrap(bank.session,diffs)}
    save_json(OUT/target/"summary.json",result)
    print(target, len(bank), {n:round(means[n]["rmse"],3) for n in methods}, flush=True)


def evaluate(models, bank, target, seed, reference=None, with_draws=True):
    reference = bank.score.mean(-1) if reference is None else reference
    records = defaultdict(list)
    draws = defaultdict(list)
    uniforms = np.random.default_rng(seed).random((8,len(bank)))
    for start in range(0,len(bank),256):
        idx = slice(start,min(start+256,len(bank)))
        sub = bank.take(idx)
        model_inputs = (sub.context,sub.plan) if sub.geometry is None else (sub.context,sub.plan,sub.geometry)
        proxy, marginal, moment, distance = models.costs(*model_inputs)
        records["proxy_delta"].append(proxy[:,0].mean(-1) - proxy[:,1].mean(-1))
        for name, (prob, corrected) in designs(proxy,marginal,moment,distance).items():
            local = exact_evaluation(prob,proxy if corrected else np.zeros_like(proxy),
                                     sub.score,reference[idx],uniforms[:,idx])
            sample = local.pop("draw")
            if with_draws:
                draws["draw_"+name].append(sample)
            for field,value in local.items():
                records[field+"_"+name].append(value)
    record = {k:np.concatenate(v) for k,v in records.items()}
    draw = {k:np.concatenate(v,axis=1) for k,v in draws.items()}
    save_arrays(OUT/target/"labels.npz", **base_fields(bank), proxy_delta=record["proxy_delta"], **draw)
    save_arrays(OUT/target/"conditional.npz",token=bank.token, session=bank.session,
                reference_arms=reference, **record)
    summarize(bank,record,reference,target)


def fit(use_geometry):
    start = time.monotonic()
    train = archive_inputs("TRAIN",use_geometry)
    roles = stable_roles(train)
    if use_geometry:
        from scene_feedback import fit_scene_models
        models, splits = fit_scene_models(train,roles)
    else:
        models, splits = fit_models(train, roles)
    OUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(models,OUT/"source-models.joblib")
    save_json(OUT/"calibration.json", {"proxy_shrinkage":models.shrink, "splits":splits,
              "fit_seconds":time.monotonic()-start,"role_salt":"icml27-paired-field-20261130-v1"})
    calibration = train.take(roles != "acquisition")
    save_arrays(OUT/"calibration/labels.npz",**base_fields(calibration))
    print("Source models frozen", time.monotonic()-start, flush=True)
    evaluate(models,train.take(roles=="acquisition"),"acquisition",67331)


def check_source_drives(sessions):
    with np.load(OUT/"calibration/labels.npz") as a, np.load(OUT/"acquisition/labels.npz") as b:
        overlap = set(sessions) & (set(a["session"]) | set(b["session"]))
    if overlap:
        raise ValueError(f"Evaluation shares source drives: {overlap}")


def evaluate_archive(use_geometry):
    bank = archive_inputs("TUNE",use_geometry)
    check_source_drives(bank.session)
    evaluate(joblib.load(OUT/"source-models.joblib"),bank,"validation",193673)


def evaluate_fresh(args):
    with np.load(args.fresh) as raw:
        if not np.all(raw["valid"]):
            raise ValueError("Lockbox contains failed requests; report missingness and resolve denominator first")
        token = raw["token"].astype("S16")
        sessions = raw["session"].astype("S48")
        plan = raw["trajectories"]
        score = raw["scores_0_100"].astype(np.float64)
        branch = [k.decode() if isinstance(k,bytes) else str(k) for k in raw["branch"]]
    check_source_drives(sessions)
    if branch != ["il_greedy","rl_greedy","rl_sampled"] or score.shape != (128,3,32):
        raise ValueError(f"Unexpected lockbox {branch} {score.shape}")
    rows = json.loads(args.context.read_text())
    context = np.stack([context_features(rows[k.decode()]) for k in token])
    geometry = None
    if args.scene:
        with np.load(TASK/"results/risk-geometry/lockbox.npz") as risk:
            if not np.array_equal(risk["token"].astype("S16"),token):
                raise ValueError("Fresh geometry/candidate order differs")
            geometry = risk["risk"]
    models = joblib.load(OUT/"source-models.joblib")
    for name, arms in (("heads",(0,1)),("rationales",(1,2))):
        for block, other in ((0,1),(1,0)):
            chosen, held = slice(16*block,16*(block+1)), slice(16*other,16*(other+1))
            local_risk = None if geometry is None else geometry[:,arms,chosen]
            bank = Bank(token,sessions,context,plan[:,arms,chosen],score[:,arms,chosen],local_risk)
            reference = score[:,arms,held].mean(-1)
            evaluate(models,bank,f"external_{name}_block{block}",4313+block,reference,False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","validation","fresh"))
    parser.add_argument("--fresh",type=Path)
    parser.add_argument("--context",type=Path,default=TASK/"inputs/lockbox-context.json")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--scene",action="store_true")
    args = parser.parse_args()
    if args.scene != (OUT.name=="feedback-scene"):
        parser.error("Set FEEDBACK_RUN=feedback-scene when using --scene")
    with threadpool_limits(limits=args.threads):
        if args.stage=="fit":
            fit(args.scene)
        elif args.stage=="validation":
            evaluate_archive(args.scene)
        else:
            evaluate_fresh(args)
