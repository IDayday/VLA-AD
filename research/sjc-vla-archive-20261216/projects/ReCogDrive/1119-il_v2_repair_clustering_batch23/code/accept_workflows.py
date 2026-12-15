"""Validate complete populations and build the paired three-seed result table."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frozen/workflow_v1"))
from b21_common_v1 import B16, B22, read, ref, save, stamp
from dispatch_workflows import SEEDS

FROZEN = ("spherical_k32", "average_k32", "ward_k32", "gmm_k32", "dbscan_k11",
          "dbscan_match_all_k11", "dbscan_match_retained_k11")
POPULATIONS = ("TRAIN", "TUNE", "TEST")
COUNTS = {"TRAIN":85813, "TUNE":17475, "TEST":12146}


def groups():
    result = list(FROZEN)
    path = ROOT / "screening/hierarchy_v1/decision/COMPLETE.json"
    if not path.exists():
        return result, False
    for winner in read(path)["winners"]:
        if winner["bank"] not in result:
            result.append(winner["bank"])
    return result, True


def variants():
    bank_names, cuts_frozen = groups()
    pairs = [(name,design) for name in bank_names for design in ("translation","selected")]
    return pairs + [("spherical_k48","translation")], cuts_frozen


def expected_cases():
    proof = read(B16 / "resources/PHYSICAL_INPUTS.json")
    return read(proof["cases"]["path"])["cases"]


def seed_result(bank, seed, cases, by_population):
    if bank == "spherical_k32" and seed == 20261027:
        w = B22 / "REPAIR_S0/workflow_v1"
        config = B22 / "configs/REPAIR_S0_V1.json"
        reused = True
    else:
        w = ROOT / "workflows" / bank / "v1" / f"s{seed}"
        config = w.with_suffix(".json")
        reused = False
    freeze_path = w / "F_FROZEN_SELECTION.json"
    if not freeze_path.is_file():
        return None
    chosen = read(freeze_path)
    assert chosen["uses_TEST"] is False and chosen["all_curves_complete"]
    epoch = chosen["epoch"]
    tune = [read(r["path"]) for r in chosen["all_required_TUNE"]]
    assert {t["epoch"] for t in tune} == set(range(5))
    assert all(t["population"] == "TUNE" and t["scenes"] == COUNTS["TUNE"] for t in tune)
    assert max(tune, key=lambda r:(r["ePDMS"],-r["epoch"]))["epoch"] == epoch
    members = {}
    test = None
    for pop, ids in by_population.items():
        path = w/"evaluation/formal"/f"epoch{epoch}"/pop/"COMPLETE.json"
        if not path.is_file():
            return None
        d = read(path)
        assert d["population"] == pop and d["epoch"] == epoch and d["scenes"] == COUNTS[pop]
        assert d["ordinary"] and d["single_front"] and not d["engineering_only"] and d["exact_selected_policy_EC"]
        with np.load(d["result"]["path"], allow_pickle=False) as f:
            assert np.array_equal(np.sort(ids), f["indices"])
            scores = f["selected_per_noise"]
            picked = f["choice"]
            assert scores.shape == (len(ids),5) and np.isfinite(scores).all()
            assert picked.shape == (len(ids),) and (picked >= 0).all()
        assert abs(scores.mean() - d["ePDMS"]) < 1e-8
        base = np.array([cases[i]["base_own"] for i in ids])
        assert abs(base.mean()-d["Base_ePDMS"]) < 1e-8
        choice_hist = np.bincount(picked)
        delta = scores.mean(1)-base.mean(1)
        buckets = []
        for condition, mask in [("Base<70",base.mean(1)<70), ("70–90", (base.mean(1)>=70)&(base.mean(1)<=90)), ("Base>90",base.mean(1)>90)]:
            buckets.append(dict(cohort=condition, scenes=int(mask.sum()), intervention_rate=float((picked[mask]!=0).mean()),
                                mean_gain=float(delta[mask].mean()), harm_rate=float((delta[mask] < -1e-8).mean()),
                                net_population_gain=float(delta[mask].sum()/len(delta))))
        members[pop] = dict(score=float(scores.mean()), S0=float(scores[:,0].mean()), base=float(base.mean()),
                            delta=float(delta.mean()), per_noise=scores.mean(0).tolist(), choices=choice_hist.tolist(),
                            cohorts=buckets, evaluation=ref(path))
        if pop == "TEST":
            test = scores.mean(1)
            e4 = w/"evaluation/formal/epoch4/TEST/COMPLETE.json"
            if not e4.is_file():
                return None
            members[pop]["E4_reference"] = ref(e4)
    return dict(seed=seed, epoch=epoch, reused_B22_already_matched=reused, config=ref(config),
                TUNE_decision=ref(freeze_path), population=members), test


def mean_stats(rows):
    return {p:{metric:float(np.mean([r["population"][p][metric] for r in rows]))
               for metric in ("score","S0","base","delta")} |
              {"sample_SD":float(np.std([r["population"][p]["score"] for r in rows], ddof=1))}
            for p in POPULATIONS}


def interval(diff, test_session, levels):
    rng = np.random.default_rng(2026111923)
    keys, inverse = np.unique(test_session, return_inverse=True)
    means = diff.mean(0)
    n = np.bincount(inverse)
    z = np.bincount(inverse, weights=means)
    sampled = rng.integers(0, len(keys), size=(5000,len(keys)))
    trials = z[sampled].sum(1)/n[sampled].sum(1)
    return dict(mean=float(means.mean()), by_seed=diff.mean(1).tolist(),
                interval={str(p):np.quantile(trials, [(1-p)/2, (1+p)/2]).tolist() for p in levels})


def oracle_rows(bank):
    if bank == "spherical_k32":
        path = ROOT / "feedback/spherical_k32/reused_s0_oracle_v1/COMPLETE.json"
        return {r["population"]:r["S0_Oracle"] for r in read(path)["rows"]}, ref(path)
    path = ROOT / "feedback" / bank / "merged_v1/COMPLETE.json"
    vals = read(path)
    assert vals["noises"] == [0] and vals["scenes"] == sum(COUNTS.values())
    return {r["population"]:r["S0_joint_oracle"] for r in vals["rows"]}, ref(path)


def run(out, partial):
    cases = expected_cases()
    ids = {p:np.array([c["global_index"] for c in cases if c["population"]==p]) for p in POPULATIONS}
    assert {p:len(v) for p,v in ids.items()} == COUNTS
    sessions = np.array([cases[i]["session"] for i in ids["TEST"]])
    recipes, cuts_frozen = variants()
    scientific, effects, missing = {}, {}, []
    for name,design in recipes:
        bank = name if design=="translation" else name+"_selected_ops"
        key = (name,design)
        manifest = ROOT/"libraries"/bank/"COMPLETE.json"
        if not manifest.exists():
            missing.append(dict(group=name, design=design, cause="bank_not_frozen"))
            continue
        library = read(manifest)
        source = library.get("equivalent_to") or bank
        rows, scores = [], []
        for seed in SEEDS:
            result = seed_result(source,seed,cases,ids)
            if result is None:
                missing.append(dict(group=name, design=design, seed=seed, cause="incomplete_ordinary_workflow"))
            else:
                row, values = result
                rows.append(row)
                scores.append(values)
        if len(rows) != len(SEEDS):
            continue
        stats = mean_stats(rows)
        ceilings, evidence = oracle_rows(source)
        for p in ids:
            stats[p]["joint_S0_oracle"] = ceilings[p]
            stats[p]["S0_selection_gap"] = ceilings[p]-stats[p]["S0"]
            assert stats[p]["S0_selection_gap"] >= -1e-8
        scientific[key] = dict(group=name,design=design, library=ref(manifest), K=library["K"],
                  bank_reused=source!=bank, seeds=rows, means=stats, oracle=evidence)
        effects[key] = np.stack(scores)
    pairings = {}
    for (group, design), effect in effects.items():
        baseline = effects.get(("spherical_k32",design))
        if baseline is not None and group != "spherical_k32":
            levels = [.95, .9875] if design=="translation" and group in ("average_k32","ward_k32","gmm_k32","dbscan_k11") else [.95]
            pairings[f"{group}|{design}|vs_spherical"] = interval(effect-baseline, sessions, levels)
        if design=="selected" and (group,"translation") in effects:
            own = effect-effects[(group,"translation")]
            pairings[f"{group}|operator_effect"] = interval(own, sessions, [.95, .99] if group in FROZEN[:5] else [.95])
            if group in ("average_k32","ward_k32","gmm_k32") and ("spherical_k32","selected") in effects:
                origin = effects[("spherical_k32","selected")]-effects[("spherical_k32","translation")]
                pairings[f"{group}|operator_interaction"] = interval(own-origin, sessions, [.95])
    matching = (
        ("ward_k48", "ward_k32"),
        ("ward_k48", "spherical_k48"),
        ("dbscan_match_all_k11", "spherical_k32"),
        ("dbscan_match_retained_k11", "dbscan_match_all_k11"),
        ("dbscan_k11", "dbscan_match_retained_k11"),
    )
    for group, anchor in matching:
        for design in ("translation","selected"):
            if (group,design) in effects and (anchor,design) in effects:
                difference = effects[(group,design)] - effects[(anchor,design)]
                pairings[f"{group}|{design}|vs_{anchor}"] = interval(difference, sessions, [.95])
    k_capacity = ("ward_k48","ward_k32","spherical_k48","spherical_k32")
    if all((name,"translation") in effects for name in k_capacity):
        ward48,ward32,sphere48,sphere32 = (effects[(k,"translation")] for k in k_capacity)
        pairings["ward_k48|K_growth_interaction"] = interval((ward48-ward32)-(sphere48-sphere32),sessions,[.95])
    if not partial:
        assert cuts_frozen and not missing, missing
    value = dict(status="PASS_B23_FULL_SCIENTIFIC_WORKFLOWS" if not missing and cuts_frozen else "B23_PARTIAL_PROGRESS",
                 time=stamp(), counts=COUNTS, seeds=list(SEEDS), rows=list(scientific.values()),
                 hierarchy_cuts_frozen=cuts_frozen, paired_TEST_effects=pairings, missing=missing,
                 bootstrap_seed=2026111923, replicates=5000, unit="test_session", practical_delta=.10)
    save(out,value,replace=partial)
    print(value["status"], len(scientific), len(missing), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--partial",action="store_true")
    a = p.parse_args()
    run(a.out,a.partial)
