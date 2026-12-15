"""Inspect S0 repair opportunities and behavior with neighboring frames fixed to Base."""
from pathlib import Path
import sys

import numpy as np

from accept_workflows import ROOT, expected_cases, read, ref, save, variants


def feedback(bank):
    if bank == "spherical_k32":
        source = read(ROOT / "feedback/spherical_k32/reused_s0_oracle_v1/COMPLETE.json")
        metadata = Path(source["original_five_noise_feedback_ref"]["path"])
    else:
        metadata = ROOT / "feedback" / bank / "merged_v1/COMPLETE.json"
    if not metadata.exists():
        return None
    receipt = read(metadata)
    records = receipt["arrays"]
    return metadata, receipt, tuple(np.load(records[k], mmap_mode="r") for k in (
        "trajectories", "conditional_marginal",
    ))


def conditional_statistics(bank, receipt, plans, ids):
    if not receipt.get("per_scene_delta"):
        return []
    parent = read(bank["source_bank"]["path"])
    source = feedback(parent["name"])
    assert source is not None
    _, _, (parent_plans, _) = source
    with np.load(parent["library"]["path"],allow_pickle=False) as f:
        static = f["delta"].astype(np.float64)
    physical = np.load(receipt["per_scene_delta"],mmap_mode="r")
    active = [r for r in bank["entries"] if r["method"] != "translation"]
    rows = []
    for entry in active:
        slot = entry["slot"]
        shift = physical[ids,slot].astype(np.float64)
        size = np.linalg.norm(shift,axis=1)
        valid = size > 1e-12
        cosine = (shift[valid] @ static[slot]) / (size[valid] * np.linalg.norm(static[slot]))
        difference = plans[ids,slot,0,-1,:].astype(np.float64) - parent_plans[ids,slot,0,-1,:]
        difference[:,2] = np.arctan2(np.sin(difference[:,2]),np.cos(difference[:,2]))
        assert np.isfinite(cosine).all() and np.isfinite(difference).all()
        rows.append(dict(slot=slot,operator=entry["method"],
                         mean_physical_RMS=float(size.mean()/np.sqrt(384)),
                         cosine_median_with_translation=float(np.median(cosine)) if len(cosine) else None,
                         fraction_of_zero_shifts=float((~valid).mean()),
                         mean_abs_endpoint_delta_vs_translation=np.abs(difference).mean(axis=0).tolist()))
    return rows


def population_statistics(plans, marginal, ids, base, selections):
    threshold = .001
    selected = np.stack(selections) if selections else None
    if selected is not None:
        assert selected.shape[1] == len(ids)
        assert selected.min() >= 0 and selected.max() < plans.shape[1]
    best = np.zeros(len(ids))
    count = np.zeros(len(ids), dtype=int)
    gain = np.zeros((len(selections),len(ids)))
    dimension_sum = np.zeros((plans.shape[1]-1,3))
    for start in range(0,len(ids),2048):
        segment = slice(start,start+2048)
        idx = ids[segment]
        g = marginal[idx,:,0]
        assert np.isfinite(g).all() and np.max(np.abs(g[:,0])) < 1e-8
        best[segment] = g.max(axis=1)
        usable = (g[:,1:] > threshold) & (g[:,1:] >= best[segment,None] - 1.)
        count[segment] = usable.sum(axis=1)
        if selected is not None:
            gain[:,segment] = g[np.arange(len(idx)),selected[:,segment]]
        ending = plans[idx,:,0,-1,:].astype(np.float64)
        shift = ending[:,1:] - ending[:,:1]
        shift[...,2] = np.arctan2(np.sin(shift[...,2]),np.cos(shift[...,2]))
        assert np.isfinite(shift).all()
        dimension_sum += np.abs(shift).sum(axis=0)
    out = dict(scenes=len(ids), positive_local_opportunity=float((best>threshold).mean()),
               multiple_positive_within_one_point=float((count>=2).mean()),
               mean_best_local_gain=float(best.mean()),
               expert_mean_abs_endpoint_delta=(dimension_sum/len(ids)).tolist())
    if selected is not None:
        cohort = []
        for label,mask in (("Base<70",base<70),("70–90",(base>=70)&(base<=90)),("Base>90",base>90)):
            had_chance = mask & (best > threshold)
            cohort.append(dict(cohort=label, scenes=int(mask.sum()), local_opportunities=int(had_chance.sum()),
                local_opportunity_missed=float((gain[:,had_chance] <= threshold).mean()) if had_chance.any() else None,
                local_loss=float((best[None,mask]-gain[:,mask]).mean()) if mask.any() else None))
        out["policy_conditional_statistics"] = cohort
    return out


def main(out, result=None):
    cases = expected_cases()
    pop_ids = {p:np.array([c["global_index"] for c in cases if c["population"]==p])
               for p in ("TRAIN","TUNE","TEST")}
    base = np.array([c["base_own"][0] for c in cases])
    recipes, _ = variants()
    policy_source = read(result) if result else {}
    require_full = policy_source.get("status") == "PASS_B23_FULL_SCIENTIFIC_WORKFLOWS"
    policies = {(r["group"],r["design"]):r for r in policy_source.get("rows",[])}
    rows = []
    for group,design in recipes:
        name = group if design=="translation" else group+"_selected_ops"
        library_path = ROOT/"libraries"/name/"COMPLETE.json"
        if not library_path.exists() and not require_full:
            continue
        library = read(library_path)
        source = feedback(library.get("equivalent_to") or name)
        if source is None:
            assert not require_full, f"Missing verified feedback for {name}"
            continue
        metadata,receipt,(plans,marginal) = source
        assert plans.shape[:2] == marginal.shape[:2] == (len(cases),library["K"]+1)
        populations = {}
        policy = policies.get((group,design))
        for p,ids in pop_ids.items():
            selected = []
            if policy:
                for seed in policy["seeds"]:
                    record = read(seed["population"][p]["evaluation"]["path"])
                    with np.load(record["result"]["path"],allow_pickle=False) as f:
                        assert np.array_equal(ids,f["indices"])
                        selected.append(f["choice"])
            populations[p] = population_statistics(plans,marginal,ids,base[ids],selected)
        matched = conditional_statistics(library,receipt,plans,pop_ids["TEST"])
        rows.append(dict(group=group,design=design,source=ref(metadata),population=populations,
                         TEST_conditional_slots_vs_translation=matched))
    save(out,dict(status="PASS_B23_S0_BEHAVIOR_DIAGNOSTICS",noise="S0",background="Base neighbors",
                  positive_threshold=.001, near_best_threshold=1., rows=rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
