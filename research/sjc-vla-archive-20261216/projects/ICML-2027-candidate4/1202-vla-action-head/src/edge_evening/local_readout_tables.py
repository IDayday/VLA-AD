"""Generate the 94/92 evaluation tables from bound native receipts."""

import csv
import json
from datetime import datetime, timezone
from math import isclose
from pathlib import Path
from statistics import mean

if __package__:
    from .transfer_new import digest, read
else:
    from transfer_new import digest, read


TASK = Path(__file__).resolve().parents[2]
BASE = TASK / "runtime/edge-local-consensus"
CONTROL = BASE / "control-audit"
NOMINEE = "behavior-pull-e80-r400"
TRANSFER = "behavior-local-pull-e80-r400"
LABELS = {
    NOMINEE: "B-selected gated behavior pull", TRANSFER: "Local cluster mean with gated pull",
    "same-epsilon-hard": r"Same-$\epsilon$ hard behavior choice",
    "same-gate-winner-pull": "Fixed winner with the same pull gate",
    "same-epsilon-ungated": r"Same-$\epsilon$ ungated pull",
    "six-components": "Fixed six-component winner", "drivor-mean": "Three-head DrivoR mean",
}
CONTROLS = ("same-epsilon-hard", "same-gate-winner-pull", "same-epsilon-ungated")
WAYMO = ("local-nominee", "local-transfer", "local-hard-behavior", "local-drivor-mean", "local-same-epsilon-ungated")
HUG = {
    "local-nominee": LABELS[NOMINEE], "local-hard-behavior": r"Source hard behavior control ($\epsilon=0.0025$)",
    "local-same-epsilon-ungated": "Same-margin ungated pull",
    "local-same-epsilon-hard": r"Exact-margin hard control ($\epsilon=0.008$)",
    "winner": "Original 64-slot proposer", "world-point-v2": "Single trajectory, same World4Scorer teacher",
    "compact-nominee": "Source-B direct student", "native-soft-mix": "Earlier calibrated proposal head",
    "expert": "Original G2 expert reference",
}
ALTERNATE_SEEDS = (271012, 271071, 271072, 271073, 271074)
ALTERNATE_RULES = ("hard", "gated", "ungated")


def navsafe_paired_evidence(new=False):
    root = TASK / "runtime/edge-external/navsafe"
    policies = (NOMINEE, "hard-behavior") if new else ("native-soft-mix", "winner")
    if new:
        root = root / "local-consensus"
    panel = root / "paired-aggregate-v1"
    if new and not (panel / "complete.json").is_file():
        panel = root / "paired-aggregate-crosscheck-v1"
    receipt = panel / "complete.json"
    if not receipt.is_file():
        return None
    pair, freeze = read(receipt), root / "freeze.json"
    scores, d = pair["native"], pair["main_minus"][policies[1]]
    source = read(freeze)["rows"]
    if new:
        recipes = lambda rows: {s["token"]:(s["recipe_sha256"],s["source_recording"]) for s in rows}
        if recipes(source) != recipes(read(root.parent / "freeze.json")["rows"]):
            raise ValueError("The earlier and more recent NavSafe cohorts used different simulator recipes")
    if (pair["status"] != "NAVSAFE_280_MATCHED_G2_PPU_COMPLETE" or pair["seed"] != 0
            or (pair["scenes"], d["paired_scenes"], d["recordings"]) != (280, 280, 43)
            or set(scores) != set(policies) or any((scores[k]["valid"], scores[k]["unscorable"]) != (280, 0) for k in policies)
            or pair["freeze_sha256"] != digest(freeze) or len({s["source_recording"] for s in source}) != 43):
        raise ValueError("A paired NavSafe evaluation changed its population or model identities")
    path = panel / "paired-scenes.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (pair["paired_scenes_sha256"] != digest(path) or len(rows) != 280
            or {r["token"] for r in rows} != {s["token"] for s in source}
            or any(not isclose(mean(float(r[k]) for r in rows),scores[k]["score"],rel_tol=0.,abs_tol=1e-10) for k in policies)
            or not isclose(mean(float(r[policies[0]])-float(r[policies[1]]) for r in rows),d["delta"],rel_tol=0.,abs_tol=1e-10)):
        raise ValueError("NavSafe scores no longer bind the 280 matched real scenes")
    return {"scores": {k:scores[k]["score"] for k in policies}, "scenes": len(rows), "recordings": d["recordings"],
            "paired": {"difference": d["delta"], "ci95": d["recording_bootstrap_ci95"]}, "receipt": str(receipt.relative_to(TASK)),
            "independent_aggregation": panel.name == "paired-aggregate-crosscheck-v1"}


def navsafe_expert_evidence():
    root = TASK / "runtime/edge-external/navsafe"
    panel = root / "local-consensus-native-expert-v1"
    receipt = panel / "complete.json"
    if not receipt.is_file():
        return None
    d = read(receipt); comparison = d["main_minus"]["expert"]
    scores = d["scores"]; keys = (NOMINEE,"hard-behavior","expert")
    bindings = {"native":digest(root / "freeze.json"),"local":digest(root / "local-consensus/freeze.json")}
    if (d["status"] != "NAVSAFE_NATIVE_EXPERT_AND_SAME_MENU_PAIRED_COMPLETE" or d["freeze_sha256"] != bindings
            or (d["cases"],comparison["paired_scorable"],comparison["source_recordings"]) != (280,280,43)
            or set(scores) != set(keys) or any((v["scored"],v["unscorable"]) != (280,0) for v in scores.values())
            or any(digest(Path(p)) != h for p,h in d["source_aggregates"].items())):
        raise ValueError("The completed expert comparison changed model identities or native coverage")
    p = panel / "paired-scores.csv"
    with p.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (d["paired_scores_sha256"] != digest(p) or len(rows) != 280 or len({r["scene"] for r in rows}) != 280
            or len({r["source_recording"] for r in rows}) != 43
            or any(not isclose(mean(float(r[a]) for r in rows),scores[a]["mean"],rel_tol=0.,abs_tol=1e-10) for a in keys)
            or not isclose(mean(float(r[NOMINEE])-float(r["expert"]) for r in rows),comparison["mean"],rel_tol=0.,abs_tol=1e-10)):
        raise ValueError("Expert native scores no longer bind 280 matched real episodes")
    hard_receipt=root/"source-hard-original64-expert-v1/full/complete.json"
    hard=None
    if hard_receipt.is_file():
        source_hard=read(hard_receipt); entry=source_hard["delta_same_scene"]["expert"]
        if (source_hard["status"]!="NAVSAFE_HARD_NATIVE_SAME_SCENE_CONTROLS" or source_hard["hard_identity"]!="hard-behavior"
                or source_hard["input_freeze_sha256"]!=bindings["native"] or (entry["scorable"],entry["recordings"])!=(280,43)
                or any(not isclose(entry["paired_means"][k],scores[k]["mean"],rel_tol=0.,abs_tol=1e-10) for k in ("expert","hard-behavior"))):
            raise ValueError("Source hard and native expert do not use the same 280-scene pair")
        hard={"difference":entry["delta"],"ci95":entry["recording_cluster_ci95"],"receipt":str(hard_receipt.relative_to(TASK))}
    return {"score":scores["expert"]["mean"],"nominee_minus":{"difference":comparison["mean"],"ci95":comparison["ci95_source_recordings"]},
            "hard_minus":hard,"receipt":str(receipt.relative_to(TASK))}


def intermediate_native_evidence():
    home = TASK / "runtime/edge-intermediate-native/A"
    path = home / "paired.json"
    if not path.is_file():
        return None
    d = read(path)
    if ((d["scenes"],d["recordings"]) != (1024,85) or d["actions"] != digest(home / "commands.npz")
            or d["frozen"] != digest(home.parent / "freeze.json") or set(d["results"]) != {"v1","v2"}
            or any(r["native"] != digest(home / v / "complete.json") for v,r in d["results"].items())):
        raise ValueError("Intermediate replay changed the source roster, commands or protocol receipts")
    return d


def native(home, proto):
    root = home / f"native-{proto}"
    path = root / "complete.json"
    lock = home / "exports.json"
    r, ex = read(path), read(lock)
    proof = read(home / f"{proto}-verified.json")
    expected = {"v1": 12146, "v2": 12146, "navhard": 5912}[proto]
    if (r["scenes"] != expected or not r["full_split_covered"] or r["protocol"] != proto
            or proof["native_sha256"] != digest(path) or proof["export_sha256"] != digest(lock)
            or {k: v["sha256"] for k, v in r["predictions"].items()} != ex["files"]
            or (proto == "navhard" and r["groups"] != 225)):
        raise ValueError(f"Unverified formal result for {home}, {proto}")
    return {name: r["models"][alias]["value"] for name, alias in ex["aliases"].items()}, digest(path), ex


def seed_evidence():
    root = BASE / "seed-robustness"
    cohorts = {"confirm": (6895, 23), "TEST": (12146, 44)}
    receipts = {k: root / k / "paired.json" for k in cohorts}
    if not all(p.is_file() for p in receipts.values()):
        return {}
    expected_models = {f"s{seed}-{r}" for seed in ALTERNATE_SEEDS for r in ALTERNATE_RULES}
    results = {}
    for split, path in receipts.items():
        row = read(path)
        if ((row["rows"], row["recordings"]) != cohorts[split] or row["split"] != split
                or row["status"] != "ALTERNATE_GENERATOR_READOUTS_ACCEPTED"
                or row["freeze"] != digest(root / "frozen-policy.json")
                or row["forecasts"] != digest(path.with_name("exports.json")) or set(row["results"]) != {"v1", "v2"}):
            raise ValueError(f"The reported alternate-seed population changed for {split}")
        for protocol, result in row["results"].items():
            if (result["native"] != digest(path.parent / f"native-{protocol}/complete.json")
                    or set(result["scores"]) != expected_models):
                raise ValueError(f"The alternate-seed receipt changed for {split} {protocol}")
        results[split] = row
    return results


def locomotion_evidence():
    root = BASE.parent / "edge-local-locomotion"
    source = root / "paired.json"
    if not source.is_file() or not (root / "full-A.json").is_file():
        return {}
    proof = read(source)
    initial = read(root / "full-A.json")
    if (initial["rows"], initial["recordings"]) != (72075,85) or initial["frozen"] != digest(root / "freeze.json") or proof["frozen"] != initial["frozen"]:
        raise ValueError("Changed original local-motion source coverage or pre-registration")
    for role, row in proof["cohorts"].items():
        for protocol, values in row["results"].items():
            if digest(root / f"evaluations/{role}/native-{protocol}/complete.json") != values["native"]:
                raise ValueError("Changed matched native longitudinal projections")
    closed = root / "hugsim-native-paired.json"
    if closed.is_file():
        accepted = read(closed)
        receipt = BASE.parent / f"edge-evening/hugsim/corrected_heading_v1/{accepted['arm']}/full/complete.json"
        if (accepted["scenes"], accepted["reconstructions"]) != (436,81) or digest(receipt) != accepted["native"]:
            raise ValueError("The physical repair lacks complete same-controller evidence")
    else:
        accepted = None
    return {"A": initial, "panels": proof, "closed": accepted}


def teacher_reference_evidence():
    root = BASE.parent / "edge-matched-teacher-reference"
    files = {"design": root / "frozen-B.json", "confirm": root / "source-accepted.json"}
    if not all(p.is_file() for p in files.values()):
        return {}
    b, c = read(files["design"]), read(files["confirm"])
    if c["source_B"] != digest(files["design"]) or b["registered"] != digest(root / "source-freeze.json"):
        raise ValueError("Changed the preoutcome matched-teacher decision")
    panels = {"design": b["design"], "confirm": c["confirmation"]}
    for role, data in panels.items():
        home = root / "evaluations" / role
        if data["forecasts"] != digest(home / "exports.json"):
            raise ValueError("Changed the matched-teacher forecasts evaluated under both protocols")
        for v, row in data["native"].items():
            if row["receipt"] != digest(home / f"native-{v}/complete.json"):
                raise ValueError("Changed the matched-teacher raw native evaluation")
    return {"panels": panels, "decision": c["status"], "nomination": c["nomination"]}


def evidence():
    policy_path = BASE / "frozen-policy.json"
    strategy = read(policy_path)
    if (strategy["single_nomination"], strategy["transfer_nomination"], strategy["rows"],
            strategy["full_source_extended_comfort"]) != (NOMINEE, TRANSFER, 6843, 5675):
        raise ValueError("The source B selection or native coverage changed")
    test = BASE / "official/TEST"
    pdms, s1, e1 = native(test, "v1")
    epdms, s2, e2 = native(test, "v2")
    if e1 != e2 or e1["bound"] != digest(policy_path) or digest(test / f"{NOMINEE}.json") != e1["files"][NOMINEE]:
        raise ValueError("The two headline scores refer to different predictions")

    c_path = BASE / "confirm-paired.json"
    c = read(c_path)
    if c["frozen"] != digest(policy_path) or (c["rows"], c["recordings"],
            c["protocols"]["v2"]["valid_extended_comfort"]) != (6895, 23, 5750):
        raise ValueError("Independent C verification changed")
    for v in ("v1", "v2"):
        if c["protocols"][v]["native"] != digest(BASE / f"evaluations/confirm/native-{v}/complete.json"):
            raise ValueError("Independent C native acceptance changed")

    match = {}
    partial = CONTROL / "v2-confirm-test-verified.json"
    for split, folder in (("confirm", "evaluations/confirm"), ("TEST", "official/TEST"), ("NAVHARD", "official/NAVHARD")):
        where = CONTROL / folder
        current = where / "paired.json"
        if current.is_file():
            row = read(current)
            if row["status"] != "LOCAL_GEOMETRY_CONTROLS_PAIRED" or row["geometry"] != digest(where / "geometry.json"):
                raise ValueError("The paired control or its geometry changed")
            for v, data in row["results"].items():
                metric = "value" if v == "navhard" else "score"
                if (data["original"] != digest(BASE / folder / f"native-{v}/complete.json")
                        or data["controls"] != digest(where / f"native-{v}/complete.json")):
                    raise ValueError("A published matched native scorer receipt changed")
                match[(split, v)] = {arm: {"value": data["means_pp"][arm][metric],
                                          **data["nominee_minus_control"][arm][metric]} for arm in CONTROLS}
        elif split != "NAVHARD" and partial.is_file():
            row = read(partial)["results"][split]
            if (row["old_receipt"] != digest(BASE / folder / "native-v2/complete.json")
                    or row["matched_receipt"] != digest(where / "native-v2/complete.json")):
                raise ValueError("The independent v2 pair no longer binds the real evaluations")
            match[(split, "v2")] = {k: {"value": v["score"], "diff": v["nominee_minus"], "ci95": v["ci95"]}
                                      for k, v in row["matched"].items()}
    if ("TEST", "v2") not in match or ("confirm", "v2") not in match:
        raise ValueError("The current readout requires the verified native v2 ablations")

    navhard = {}
    for location in (BASE, CONTROL):
        home = location / "official/NAVHARD"
        if (home / "navhard-verified.json").is_file():
            navhard.update(native(home, "navhard")[0])

    geometry = {}
    for split, folder in (("C", "evaluations/confirm"), ("NAVTEST", "official/TEST"), ("NavHard", "official/NAVHARD")):
        where = CONTROL / folder
        row = read(where / "geometry.json")
        if row["export"] != digest(where / "exports.json") or row["reconstructed_nominee"]["bitwise"]:
            raise ValueError("The frozen policy was not reconstructed for geometry comparisons")
        geometry[split] = row

    waymo = read(TASK / "results/evening-scorecard/waymo.json")
    if (waymo["frames"], waymo["sequences"]) != (479, 478):
        raise ValueError("The Waymo evaluation roster changed")
    for arm in WAYMO:
        item = waymo["scores"][arm]
        path = TASK / item["source"]
        receipt = read(path)
        if (receipt["status"] != "WOD_EXTENSION_PAIRED_ACCEPTED" or receipt["arm"] != arm
                or digest(path.with_name("row-scores.json")) != receipt["row_scores"]["sha256"]
                or item["rfs"] != receipt["results"]["paired"]["rfs_overall"]):
            raise ValueError(f"Unverified native Waymo score for {arm}")
    h = TASK / "results/evening-scorecard/hugsim/paired.json"
    hug = read(h)["protocols"].get("corrected_heading_v1", {}) if h.is_file() else {}
    for arm in HUG:
        if arm in hug.get("scores", {}):
            proof = BASE.parent / f"edge-evening/hugsim/corrected_heading_v1/{arm}/full/complete.json"
            if read(proof)["scenes"] != 436 or digest(proof) != hug["proofs"][arm]:
                raise ValueError("The corrected-heading HUGSIM coverage changed")
    motions = BASE.parent / "edge-evening/hug-control-diagnostic/paired-compact-nominee.json"
    hug_motion = read(motions) if motions.is_file() else None
    if hug_motion and (hug_motion["identical_initial_observation"] != 436
                       or hug_motion["native"] != [hug["proofs"][k] for k in ("local-nominee", "compact-nominee")]):
        raise ValueError("The motion comparison is not the matched full HUGSIM evaluation")
    hard_path = motions.with_name("paired-local-hard-behavior.json")
    hard_motion = read(hard_path) if hard_path.is_file() and "local-hard-behavior" in hug.get("proofs", {}) else None
    if hard_motion and (hard_motion["identical_initial_observation"] != 436
                        or hard_motion["native"] != [hug["proofs"][k] for k in ("local-nominee", "local-hard-behavior")]):
        raise ValueError("The hard-choice motion comparison is not the matched full HUGSIM evaluation")
    ungated_path = motions.with_name("paired-local-same-epsilon-ungated.json")
    ungated_motion = read(ungated_path) if ungated_path.is_file() and "local-same-epsilon-ungated" in hug.get("proofs", {}) else None
    if ungated_motion and (ungated_motion["identical_initial_observation"] != 436
                        or ungated_motion["native"] != [hug["proofs"][k] for k in ("local-nominee", "local-same-epsilon-ungated")]):
        raise ValueError("The ungated motion comparison is not the matched full HUGSIM evaluation")
    probe = motions.parent / "late-reversal/probe"
    reversal = None
    if (probe / "motion-audit.json").is_file():
        branches = probe / "accepted-reversal-diagnostic.json"
        reversal = read(branches)
        motion = read(probe / "motion-audit.json")
        if (reversal["status"] != "NATIVE_COMMON_PREFIX_TWO_EPISODES_VERIFIED"
                or motion["branches"] != digest(branches) or reversal["native_pair"] != digest(probe / "paired.json")
                or len(reversal["episodes"]) != 2):
            raise ValueError("The targeted native branch proof or audited horizon changed")
        reversal["motion"] = {r["scenario"]: r["motion"] for r in motion["episodes"]}
    marks = TASK.parents[1] / "compute-pool/pools/main/results"
    b_acceptance = read(marks / "c4-e4-local-design-accept.json")["time"]
    first_v2 = read(marks / "c4-e4-local-test-v2.json")["time"]
    controls_start = read(TASK / "records/edge-cluster/tasks/c4-e4-local-matched-confirm-export.json")["submitted"]
    chronology = [datetime.fromisoformat(x).astimezone(timezone.utc) for x in (b_acceptance, first_v2, controls_start)]
    if not chronology[0] < chronology[1] < chronology[2]:
        raise ValueError("The source nomination, first target read and control registration order changed")
    tune = None
    tune_root = BASE / "tune-confirmation"
    tune_result = tune_root / "official/TUNE/paired.json"
    if tune_result.is_file():
        tune = read(tune_result)
        if ((tune["rows"], tune["recordings"]) != (17475, 32)
                or tune["freeze"] != digest(tune_root / "frozen-policy.json")
                or tune["common_forecasts"] != digest(tune_result.with_name("exports.json"))
                or any(result["native"] != digest(tune_result.parent / f"native-{key}/complete.json")
                       for key, result in tune["results"].items())):
            raise ValueError("The new TUNE report does not bind the registered inputs and both native scorers")
    return {"pdms": pdms, "epdms": epdms, "native_test": (s1, s2),
            "prediction_sha256": e1["files"][NOMINEE], "C": c, "controls": match,
            "geometry": geometry, "navhard": navhard, "waymo": waymo, "hug": hug, "hug_motion": hug_motion, "hug_hard_motion": hard_motion,
            "hug_late_reversal": reversal, "hug_ungated_motion": ungated_motion, "navsafe_paired_old": navsafe_paired_evidence(),
            "navsafe_paired_new": navsafe_paired_evidence(new=True), "navsafe_expert": navsafe_expert_evidence(),
            "intermediate_native": intermediate_native_evidence(), "tune": tune,
            "seeds": seed_evidence(), "locomotion": locomotion_evidence(), "teacher_reference": teacher_reference_evidence(),
            "chronology_utc": [x.strftime("%d %b %Y %H:%M UTC") for x in chronology]}


def tex_table(head, rows, spec, title, label):
    lines = (" & ".join(row) + r" \\" for row in [head, *rows])
    header, *body = lines
    return (r"\begin{table}[ht]\centering\small" + "\n" + f"\\caption{{{title}}}\\label{{{label}}}\n"
            + f"\\begin{{tabular}}{{{spec}}}\\toprule\n" + header + "\n\\midrule\n" + "\n".join(body)
            + r"\bottomrule\end{tabular}\end{table}")


def interval(row):
    a, b = row["ci95"]
    delta = row["diff"] if "diff" in row else row["difference"]
    return f"{delta:+.3f} [{a:.3f}, {b:.3f}]"


def appendix(d):
    blank = r"\textemdash"
    block = [r"""\section{Changing the command while holding the learned heads fixed}\label{app:gated_behavior}
We use the same 64 proposals and their two predicted return probabilities from the scorer fitted with six auxiliary teacher components. An independently fitted reference averages three DrivoR trajectories in the generator's position and circular heading encoding. Let $w$ maximize the mean of the two probabilities. We keep candidate $i$ when $p_{wk}-p_{ik}\leq 0.008$ for each column $k$. We choose the remaining trajectory closest to DrivoR using its mean planar waypoint distance plus $1.5$ times its mean absolute wrapped heading error. A small score-based term breaks distance ties. If the maximum waypoint distance is at most 4 m and the maximum wrapped heading difference is at most 0.35 rad, we move the selected command one third toward DrivoR, taking a circular mean for heading. Otherwise we retain the selected command. The overall nomination averages these two trajectories only. A separately registered variant also averages a local cluster of proposals before applying the same pull. All steps use a single current observation.

The overall and transfer rules were frozen on all 6,843 scenes from 22 source B recordings, including 5,675 valid extended-comfort values. The selection criterion maximizes the worse of the margins to 94 PDMS and 92 complete ePDMS. We evaluated both frozen rules on the 6,895 scenes from 23 independent C recordings, including 5,750 valid comfort values. The respective NAVTEST v1 and v2 runs use identical submitted trajectories for each policy across all 12,146 requests and 44 recordings. The v2 evaluator computes extended comfort from neighboring submitted trajectories. Each policy still produces an individual command from its own observation. The additional mechanism controls below were specified after the first NAVTEST v2 result. All are fixed and evaluated without tuning on C or the target."""]
    c = d["C"]["protocols"]
    native_rows = []
    for arm in (NOMINEE, TRANSFER, "six-components", "drivor-mean"):
        native_rows.append([LABELS[arm], f"{c['v1']['means'][arm]:.3f}", f"{c['v2']['means'][arm]:.3f}",
                            f"{d['pdms'][arm]:.3f}", f"{d['epdms'][arm]:.3f}",
                            f"{d['navhard'][arm]:.3f}" if arm in d["navhard"] else blank])
    block.append(tex_table(["Frozen policy", "C PDMS", "C ePDMS", "Test PDMS", "Test ePDMS", "NavHard"],
                           native_rows, "lrrrrr", "Original source-frozen policies on independent C and full native target cohorts. A dash marks an unverified result in this version.", "tab:behavior_full"))
    ablations = []
    for arm in CONTROLS:
        vals = [d["controls"].get(k, {}).get(arm) for k in (("confirm", "v1"), ("confirm", "v2"), ("TEST", "v1"), ("TEST", "v2"), ("NAVHARD", "navhard"))]
        ablations.append([LABELS[arm], *[f"{v['value']:.3f}" if v else blank for v in vals[:-1]],
                          f"{d['navhard'][arm]:.3f}" if arm in d["navhard"] else blank])
    block.append(tex_table(["Fixed mechanism control", "C PDMS", "C ePDMS", "Test PDMS", "Test ePDMS", "NavHard"],
                           ablations, "lrrrrr", "Additional controls with the same proposal generator and DrivoR weights. The gated-winner arm uses the same distances and thresholds on its own reference trajectory. NavHard uses all 5,912 requests and 225 official groups whenever reported.", "tab:behavior_controls"))
    c2, v2 = d["controls"][("confirm", "v2")], d["controls"][("TEST", "v2")]
    block.append("The gated behavior pull changes complete ePDMS relative to same-margin hard selection, gated winner interpolation, and ungated behavior interpolation by "
                 + ", ".join(f"${interval(v2[k])}$" for k in CONTROLS) + " points on NAVTEST. The corresponding independent C differences are "
                 + ", ".join(f"${interval(c2[k])}$" for k in CONTROLS)
                 + ". This supports the near-best choice closest to DrivoR and the interpolation conditional on that choice. The geometry gate limits the size of the intended adjustment. Removing it increases ePDMS in both evaluations. Adding local cluster averaging yields a slightly lower NAVTEST ePDMS point estimate than the two-trajectory gated rule. Intervals resample whole recordings.")
    if ("TEST", "v1") in d["controls"]:
        v1 = d["controls"][("TEST", "v1")]
        chronology = d["chronology_utc"]
        block.append(f"The B nomination was accepted on {chronology[0]} and scores {d['pdms'][NOMINEE]:.3f}/{d['epdms'][NOMINEE]:.3f}. "
                     f"The first target v2 result arrived on {chronology[1]}. The ungated comparator was registered on {chronology[2]} "
                     f"and scores {v1['same-epsilon-ungated']['value']:.3f}/{v2['same-epsilon-ungated']['value']:.3f}. "
                     "The corresponding PDMS differences between the original nomination and all three fixed controls are "
                     + ", ".join(f"${interval(v1[k])}$" for k in CONTROLS) + ". The ungated arm remains a post-result comparator.")
    if ("NAVHARD", "navhard") in d["controls"]:
        pairs = d["controls"][("NAVHARD", "navhard")]
        block.append("The corresponding three paired NavHard differences are " + ", ".join(f"${interval(pairs[k])}$" for k in CONTROLS) + " points over 34 recordings.")
    block.append(tex_table(["Cohort", "Requests", "Behavior gate", "Winner gate", "Different gates", "Changes without gate"],
        [[k,*[f"{j[field]:,}" for field in ("rows", "behavior_gate", "winner_gate", "different_gate")],
          f"{j['changes_from_nominee']['same-epsilon-ungated']['physical']:,}"] for k,j in d["geometry"].items()],
        "lrrrrr", "Geometry audit on the full populations. Each registered proposal for the original nominee was reconstructed bit for bit. A change requires a waypoint displacement or a wrapped heading difference above $10^{-6}$.", "tab:behavior_gate_audit"))

    w = d["waymo"]["scores"]
    wlabels = [LABELS[NOMINEE], LABELS[TRANSFER], r"Older hard behavior choice, $\epsilon=0.0025$", LABELS["drivor-mean"], LABELS["same-epsilon-ungated"]]
    block.append(tex_table(["Zero-shot policy", "RFS Overall", "Four-second ADE (m)"],
        [[title,f"{w[k]['rfs']:.3f}",f"{w[k]['ade4']:.3f}"] for k,title in zip(WAYMO,wlabels,strict=True)],
        "lrr", "Waymo E2E validation over 479 human-rated frames from 478 sequences. A fixed terminal-velocity extension maps the shared four-second actions to the native five-second RFS protocol.", "tab:local_waymo"))
    wod = d["waymo"]["comparisons"]
    wdiff = [interval(wod["local-same-epsilon-ungated minus " + k]) for k in ("local-nominee","local-drivor-mean","expert")]
    block.append("The ungated readout changes Waymo RFS relative to the original B nomination, independent mean and common-horizon G2 expert by "
                 + ", ".join(f"${v}$" for v in wdiff) + ".")
    if d["navsafe_paired_old"]:
        navsafe = d["navsafe_paired_old"]; scores = navsafe["scores"]
        block.append(f"In the team PPU implementation of NavSafe-$\\infty$, the earlier calibrated proposal head and its original same-generator winner score "
                     f"{scores['native-soft-mix']:.3f} and {scores['winner']:.3f} on all {navsafe['scenes']} zero-shot episodes. "
                     f"The earlier-minus-winner difference is ${interval(navsafe['paired'])}$ with {navsafe['recordings']} source recordings. "
                     "This comparison precedes the B-selected gated behavior pull.")
    if d["navsafe_paired_new"]:
        navsafe = d["navsafe_paired_new"]; scores = navsafe["scores"]
        block.append(f"On the same {navsafe['scenes']} NavSafe-$\\infty$ episodes, the B-selected gated behavior pull and the source hard behavior choice score "
                     f"{scores[NOMINEE]:.3f} and {scores['hard-behavior']:.3f}. The paired difference is ${interval(navsafe['paired'])}$ "
                     f"over {navsafe['recordings']} source recordings. The interval includes zero. The source hard choice uses its own frozen margin.")
    if d["navsafe_expert"]:
        expert=d["navsafe_expert"]
        hard=f" The source hard choice differs from the expert by ${interval(expert['hard_minus'])}$." if expert["hard_minus"] else ""
        block.append(f"The original G2 native expert scores {expert['score']:.3f} on the same 280 episodes. "
                     f"The B-selected candidate minus the expert has a paired difference of ${interval(expert['nominee_minus'])}$."+hard)
    if d["intermediate_native"]:
        source=d["intermediate_native"]
        endpoint=[interval(source["results"][v]["four_minus_endpoint_oracle_pp"]) for v in ("v1","v2")]
        fixed=[interval(source["results"][v]["four_minus_fixed_one_third_pp"]) for v in ("v1","v2")]
        block.append(r"A follow-up on 1,024 source-A scenes replays four actual positions on the same action segment, at weights $0,1/3,2/3,1$. "
                     f"Oracle selection among the four gains ${fixed[0]}$ and ${fixed[1]}$ points over fixed one-third interpolation on v1 and within-scene v2. "
                     f"The gains over the better of the two actual endpoints are ${endpoint[0]}$ and ${endpoint[1]}$. "
                     "The interior advantage misses the preregistered support threshold for training a new selector.")
    raw = d["hug"].get("scores", {})
    rows = [[name,f"{raw[k]['hdscore']:.4f}"] for k,name in HUG.items() if k in raw]
    if rows:
        block.append(tex_table(["Corrected-heading HUGSIM policy", "HD-Score"], rows, "lr",
                               "Completed zero-shot HUGSIM runs on 436 full episodes with a fixed controller. The original G2 expert is an upstream reference.", "tab:local_hug"))
    comparison = d["hug"].get("comparisons", {}).get("compact-nominee minus local-nominee")
    if comparison:
        def nominee_difference(metric):
            value = comparison[metric]
            lo, hi = value["ci95"]
            return interval({"diff": -value["difference"], "ci95": [-hi, -lo]})

        block.append(f"The source-B gated policy transfers less well than the source-B direct student in this closed loop. "
                     f"The episode-matched HD-Score difference is ${nominee_difference('hdscore')}$ over 81 reconstructions. "
                     f"Comfort differs by ${nominee_difference('c')}$ and route completion by ${nominee_difference('rc')}$. "
                     f"The collision-free and TTC scores are higher by ${nominee_difference('nc')}$ and ${nominee_difference('ttc')}$. "
                     "These differences describe the resulting rollouts.")
    if d["hug_motion"]:
        m = d["hug_motion"]["metrics"]
        motion_rows = []
        for label, key in (("Near-stationary executed steps", "stopped_steps"), ("Backward executed steps", "backward_ego_steps"),
                           ("First waypoint behind the ego", "rearward_command_steps"), ("Position tracking error at 0.5 s (m)", "tracking_error_m")):
            factor = 1 if key == "tracking_error_m" else 100
            row = m[key]
            format_score = lambda val: f"{factor*val:.3f}"
            motion_rows.append([label, *[format_score(v) for v in row["means"]],
                                f"$ {interval({'difference': factor*row['difference'], 'ci95': [factor*v for v in row['ci95']]})} $"])
        block.append(tex_table(["Observed motion", "Gated", "Direct", "Gated minus direct"], motion_rows, "lrrr",
                               r"Closed-loop trajectory and motion audit on all 436 episodes. Step rates are expressed in percentage points, with equally weighted episodes and a 95\% reconstruction-level interval.",
                               "tab:hug_motion_audit"))
    if d["hug_hard_motion"]:
        m = d["hug_hard_motion"]["metrics"]
        stopped, backward = m["stopped_steps"]["means"], m["backward_ego_steps"]["means"]
        block.append(rf"Against the same-menu hard choice, the gated policy's HD-Score difference is ${interval(m['hdscore'])}$. "
                     rf"The gated and hard policies spend {100*stopped[0]:.2f}\% and {100*stopped[1]:.2f}\% of executed steps below 0.5 m/s, "
                     rf"and {100*backward[0]:.2f}\% and {100*backward[1]:.2f}\% in reverse. Both have frequent low-speed episodes.")
    if d["hug_ungated_motion"]:
        m=d["hug_ungated_motion"]["metrics"]
        pairs=d["hug"]["comparisons"]
        ungated="local-same-epsilon-ungated"
        pair=[interval(pairs[ungated+" minus "+k]["hdscore"]) for k in ("local-nominee","local-hard-behavior")]
        fixed=pairs["compact-nominee minus "+ungated]["hdscore"]
        direct=interval({"difference":-fixed["difference"],"ci95":[-v for v in reversed(fixed["ci95"])]})
        rev = [100*v for v in m["backward_ego_steps"]["means"]]
        stop = [100*v for v in m["stopped_steps"]["means"]]
        block.append(rf"The same-margin ungated comparison was fixed before its HUGSIM evaluation. It improves HD by ${pair[0]}$ relative to the gated arm "
                     rf"and ${pair[1]}$ relative to the source hard arm with the tighter margin. Relative to the direct student the difference is ${direct}$. "
                     rf"Removing the gate reduces actual backward steps from {rev[0]:.2f}\% to {rev[1]:.2f}\% and steps below 0.5 m/s from {stop[0]:.2f}\% to {stop[1]:.2f}\%.")
        matched=pairs.get(ungated+" minus local-same-epsilon-hard")
        if matched:
            block.append(rf"The post-HUG control holds the same $\epsilon=0.008$ and changes only interpolation. "
                         rf"The ungated-minus-hard HD difference is ${interval(matched['hdscore'])}$.")
    if d["hug_late_reversal"]:
        kitti, waymo = d["hug_late_reversal"]["episodes"]
        scores = [[v["forced_scores"][arm]["hdscore"] for arm in ("same-epsilon-hard", "drivor-mean")] for v in (kitti, waymo)]
        block.append(f"In two targeted native interventions, we forced one action after a matched replay prefix and then resumed the same gated policy. "
                     f"Hard and DrivoR yield HD-Scores {scores[0][0]:.3f}/{scores[0][1]:.3f} on the KITTI-360 episode "
                     f"and {scores[1][0]:.3f}/{scores[1][1]:.3f} on Waymo. The latter collides under both actions. "
                     "The historical KITTI-360 continuation differs from the replay even though its hard branch initially takes the same control. "
                     "This comparison describes effects at the two tested decision states.")
    if not all(k in raw for k in ("local-nominee", "local-hard-behavior", "winner", "world-point-v2")):
        block.append("The new readout, same-menu hard choice, original proposer and matched-teacher single student are registered on this same episode roster. The table includes only completed native evaluations.")
    if d["tune"]:
        tune = d["tune"]["results"]
        keys = ("b-nominee", "same-epsilon-ungated", "same-epsilon-hard", "six-components")
        rows = [[LABELS[NOMINEE if k=="b-nominee" else k],f"{tune['v1']['scores'][k]:.3f}",
                 f"{tune['v2']['scores'][k]:.3f}", f"{tune['v2']['ec_valid'][k]:,}"] for k in keys]
        block.append(tex_table(["Fixed TUNE rule", "PDMS", "Full ePDMS", "Valid extended comfort"], rows, "lrrr",
            "Additional confirmation using identical forecasts across native protocols on all 17,475 TUNE scenes from 32 recordings. The rules were frozen before this run. Earlier project models and the upstream G2 checkpoint had already used this TUNE split.", "tab:behavior_tune"))
        diff = [interval(tune[v]["paired"]["same-epsilon-ungated minus b-nominee"]) for v in ("v1", "v2")]
        block.append(f"On TUNE, the ungated rule changes PDMS by ${diff[0]}$ points and complete ePDMS by ${diff[1]}$ points relative to the gated rule. The earlier B nomination is unchanged.")
    if d["seeds"]:
        block.append(r"""\subsection{Fixed readouts across previously trained generators}
This follow-up holds the 0.008 probability margin, one-third interpolation, 4 m and 0.35 rad gate, and three-head DrivoR reference fixed. Generator 271012 uses its own readout fitted on the native and soft mixture. The four original winner repetitions use their own soft-distilled score networks. We preserve each proposal set and scorer. We fit no weights and select no variant on the independent C or official NAVTEST recordings. Both protocols read the same forecasts within each cohort.""")
        columns = [(rule, v) for rule in ALTERNATE_RULES for v in ("v1", "v2")]
        for split, label in (("confirm", "Source C"), ("TEST", "NAVTEST")):
            data = d["seeds"][split]
            rows = [[str(seed), *[f"{data['results'][v]['scores'][f's{seed}-{rule}']:.3f}" for rule, v in columns]] for seed in ALTERNATE_SEEDS]
            block.append(tex_table(["Generator", "Hard v1", "Hard v2", "Gate v1", "Gate v2", "Ungated v1", "Ungated v2"],
                                   rows, "lrrrrrr", f"Native fixed-readout results on {label} ({data['rows']:,} scenes, {data['recordings']} recordings).",
                                   f"tab:alternate_seeds_{split.lower()}"))
        keys = ("gated minus hard", "ungated minus hard", "ungated minus gated")
        table = []
        for key in keys:
            row = [key.replace("minus", r"$-$").capitalize()]
            for split in ("confirm", "TEST"):
                for v in ("v1", "v2"):
                    result = d["seeds"][split]["results"][v]["paired"]["271012"][key]
                    row.append(f"${interval(result)}$")
            table.append(row)
        block.append(tex_table(["Generator 271012", "C PDMS", "C ePDMS", "Test PDMS", "Test ePDMS"], table, "lrrrr",
                               r"Paired score changes in points with 95\% intervals over recordings for the independently calibrated second generator.", "tab:alternate_matched_intervals"))
        all_comparisons = [result["paired"][str(seed)] for cohort in d["seeds"].values()
                           for result in cohort["results"].values() for seed in ALTERNATE_SEEDS]
        positive = sum(c["ungated minus hard"]["ci95"][0] > 0 for c in all_comparisons)
        test_deltas = [r["paired"][str(seed)]["ungated minus gated"]
                       for r in d["seeds"]["TEST"]["results"].values() for seed in ALTERNATE_SEEDS]
        test_positive = sum(c["ci95"][0] > 0 for c in test_deltas)
        block.append(f"Ungated interpolation beats same-margin hard choice with a positive paired interval in {positive}/{len(all_comparisons)} "
                     f"generator, split and protocol comparisons. Removing the gate has a positive paired interval in {test_positive}/{len(test_deltas)} "
                     "NAVTEST comparisons. For 271012 on C, both gate-removal intervals include zero. The comparisons use the same recordings and are dependent.")
    if d["locomotion"]:
        motion = d["locomotion"]
        data = motion["panels"]["cohorts"]
        block.append(r"""\subsection{Post-HUGSIM conditional speed constraint}
We specified this follow-up after observing the gated policy's closed-loop stopping and backward motion. We project each 0.5-second displacement onto the midpoint of the adjacent headings. A displacement below $-0.02$ m is a backward segment. The gate requires such a segment in the original command and a DrivoR reference with no backward segment and more than 0.5 m of summed forward displacement. The original command provides the signed inverse control for both reconstructions. The comparison varies the speed lower bound in the same integrator. Commands outside the gate remain bitwise identical. We fit no new weights and fix the rule before the new source replay.""")
        a = motion["A"]
        b,c = data["design"], data["confirm"]
        block.append(f"The exact original policy has a backward segment in {a['original_negative_scenes']:,} out of {a['rows']:,} A commands. "
                     f"The gate triggers in {a['triggered']:,} A commands, {b['geometry']['base']['active']:,} B commands and {c['geometry']['base']['active']:,} C commands. "
                     f"The signed reconstruction retains {b['geometry']['signed']['negative_segments']} B segments and {c['geometry']['signed']['negative_segments']} C segments; the nonnegative reconstruction removes them in the triggered commands.")
        rows = [[label, *[f"{data[role]['results'][v]['means'][key]:.4f}" for role,v in (("design","v1"),("design","v2"),("confirm","v1"),("confirm","v2"))]]
                for key,label in (("base","Original"),("signed","Signed reconstruction"),("nonnegative","Nonnegative reconstruction"))]
        block.append(tex_table(["Conditional policy", "B PDMS", "B ePDMS", "C PDMS", "C ePDMS"], rows, "lrrrr",
                               "Native full-recording source replay. All rows use the same fixed gate. Scores are based on the trajectories actually submitted, with extended comfort included in ePDMS.", "tab:source_longitudinal_gate"))
        if motion["closed"]:
            repair = motion["closed"]
            effect = interval(repair["relative_to_original"]["hdscore"])
            block.append(f"On full corrected-heading HUGSIM the fixed conditional rule scores {repair['scores']['hdscore']:.4f}, "
                         f"with paired difference ${effect}$ relative to the original readout. The gate is exercised in {repair['triggered_episodes']} of 436 episodes.")
    if d["teacher_reference"]:
        teacher = d["teacher_reference"]
        block.append(r"""\subsection{Holding the small reference model capacity fixed}
We substitute a G2-expert distilled reference or a DrivoR-distilled reference of equal capacity and source exposure in the same proposal selector. We keep the original three-head DrivoR mean as a further control. The comparisons use the two previously fixed readouts and whole recordings in source B and C. A positive ADE change indicates closer agreement with the recorded path. The registered noninferiority margin is 0.10 points for each native protocol against both references.""")
        rows = []
        for role,name in (("design","B"),("confirm","C")):
            p=teacher["panels"][role]
            for key,title in (("hard","Hard choice"),("pull","Gated interpolation")):
                arm=key+"-drivor"
                rows.append([name+" "+title, *[f"${interval(row)}$" for row in (p["recorded_ADE"]["g2_improvement"][arm],
                  p["native"]["v1"]["g2_minus"][arm],p["native"]["v2"]["g2_minus"][arm])]])
        block.append(tex_table(["Policy", "Recorded ADE gain (m)", "PDMS change", "ePDMS change"], rows, "lrrr",
                               r"G2-distilled reference compared with the capacity-matched DrivoR-distilled reference. The 95\% intervals resample source recordings.",
                               "tab:matched_teacher_reference"))
        if teacher["decision"] == "STOP_SOURCE_EVIDENCE":
            block.append("The G2 reference improves recorded-path agreement. The gated interpolation loses native return. The hard choice misses the before-outcome noninferiority requirement, and there is no new target rollout for this comparison.")
    return "\n\n".join(block)
