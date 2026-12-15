"""Gather exact query counts, independent group pairing and hash-bound results for the development study."""
import hashlib
import json
from pathlib import Path
import numpy as np

from acquisition_dev import BOARDS,OUT,TASK,load,save


def paired(reference,alternative):
    r=np.asarray(reference);m=np.asarray(alternative)
    rng=np.random.default_rng(20261201)
    ix=rng.integers(0,len(r),size=(20000,len(r)))
    d=(r-m)[ix].sum(axis=1)/r[ix].sum(axis=1)
    return {"reference":int(r.sum()),"alternative":int(m.sum()),"saved_calls":int(r.sum()-m.sum()),
            "fraction_saved":float(1-m.sum()/r.sum()),"descriptive_cluster_bootstrap_95":np.quantile(d,[.025,.975]).tolist(),
            "groups_signed_less_equal_more":[int((m<r).sum()),int((m==r).sum()),int((m>r).sum())]}


def main():
    result={}
    for menu in BOARDS:
        old={p.stem:load(p) for p in (OUT/menu).glob("*.json")}
        ids=sorted(old)
        experts={r["id"]:r for r in load(TASK/f"results/acquisition-empirical/{menu}.json")}
        targets={r["id"]:r for r in load(TASK/f"results/acquisition-optimistic/{menu}.json")}
        intervals=load(TASK/f"results/acquisition-sandwich/{menu}-summary.json")
        refined={p.stem:load(p) for p in (TASK/f"results/acquisition-arrangement/{menu}").glob("*.json")}
        if set(experts)!=set(ids) or set(refined)!=set(ids) or set(targets)!=set(ids):
            raise ValueError("missing development receipt")
        assert all(old[i]["min_certificate"]["minimum"]<=old[i]["policies"]["fixed"]["calls"] for i in ids)
        counts={"exhaustive":sum(np.asarray(old[i]["truth_from_archived_native_receipt"]).size for i in ids)}
        counts.update({k:sum(old[i]["policies"][k]["calls"] for i in ids) for k in old[ids[0]]["policies"]})
        counts["optimistic_target"]=sum(targets[i]["shared_calls"] for i in ids)
        learned={k:sum(experts[i]["calls"]["0.9"][k] for i in ids) for k in experts[ids[0]]["calls"]["0.9"]}
        lfix=[old[i]["policies"]["independent_fixed_pilot"]["calls"] for i in ids]
        sfixed=[old[i]["policies"]["fixed"]["calls"] for i in ids]
        gbs=[experts[i]["calls"]["0.9"]["gbs"] for i in ids]
        local=[experts[i]["calls"]["0.9"]["independent_bayes"] for i in ids]
        loo=[experts[i]["calls"]["0.9"]["lookahead"] for i in ids]
        result[menu]={"groups":len(ids),"diffuse_calls":counts,"empirical90_calls":learned,
                      "coarse_certificates":intervals,
                      "continuous_gap_sweep":{"joint_inner":sum(refined[i]["exact_lower"]["minimum"] for i in ids),
                        "joint_outer":sum(refined[i]["exact_upper"]["minimum"] for i in ids),
                        "local_inner":sum(refined[i]["local_lower"] for i in ids),
                        "local_outer":sum(refined[i]["local_upper"] for i in ids),
                        "per_scene_exact_continuous":sum(refined[i]["exact_lower"]["minimum"]==refined[i]["exact_upper"]["minimum"] for i in ids),
                        "calls":{k:sum(refined[i]["calls"][k] for i in ids) for k in refined[ids[0]]["calls"]}},
                      "paired_results":{"fixed_local_to_joint":paired(lfix,sfixed),
                                        "empirical90_local_to_gbs":paired(local,gbs),
                                        "empirical90_gbs_to_lookahead":paired(gbs,loo)},
                      "bayes_prior_expectation":None if old[ids[0]]["trees"] is None else sum(old[i]["trees"]["bayes_value"] for i in ids),
                      "minimax_worst_case_sum":None if old[ids[0]]["trees"] is None else sum(old[i]["trees"]["worst_value"] for i in ids)}
    out=TASK/"results/acquisition-rollup.json"
    save(out,result)
    files=sorted((TASK/"src").glob("acquisition*.py"))
    for p in (TASK/"results").glob("acquisition*"):
        if p.is_dir():files+=sorted(p.rglob("*.json"))
        elif p.suffix==".json":files.append(p)
    save(TASK/"inputs/acquisition-release.json",{"scope":"development code, runs and reference results, no future native target files",
         "files":{str(p.relative_to(TASK)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}})


if __name__=="__main__":main()
