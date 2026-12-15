"""Seal a closed-loop-qualified, exact two-role human-reference delivery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from anchor_explore import read, unchanged
from bc_expand import bind
from human_same_anchor_study import blocked_open
from human_shared_B_exact_replay import forbidden
from navhard_a_search import inputs
from navhard_selector_actor import checked, load_module

TASK = Path(__file__).resolve().parents[2]
READY = TASK / "runtime/edge-target-explore"
DELIVERY = TASK / "delivery"
ORIGINAL = DELIVERY / "edge-g2-ab-human"
ACTOR = Path(__file__).with_name("human_final_shared_runtime.py")
WINDOW_RUNTIME = Path(__file__).with_name("human_time_window_shared_runtime.py")
HUG = TASK / "runtime/edge-evening/hugsim/corrected_heading_v1"
WOD = TASK / "runtime/edge-waymo/extensions/heads"
BASE_A = "human-six-e10-a00"
PULLBACK_A = "human-six-e10-a25"
NARROW_A = "human-six-e000-a33"
WINDOW_A = "human-v1-e10-a50-endpoint"
HARD_B = "human-v2-e40-a00"
BOUNDED_B = "human-v2-e40-r25"
ENDPOINT_B = "human-v2-e40-endpoint-fixed"


def package(version):
    return DELIVERY / ("edge-g2-ab-human-final-" + version)


def native(path, arm, kind):
    data = read(path)
    expected = 5912 if kind == "navhard" else 12146
    if data["protocol"] != kind or data["scenes"] != expected or not data["full_split_covered"]:
        raise ValueError("Full exact native evaluator coverage required")
    value = data["models"][arm]
    if kind == "navhard" and data["groups"] != 225:
        raise ValueError("Incomplete two-stage evaluation")
    if kind == "v2" and value["metric_counts"]["two_frame_extended_comfort"] != 10040:
        raise ValueError("Full two-frame comfort coverage is required")
    signed = data["predictions"][arm]
    src = checked({"path": signed["file"], "sha256": signed["sha256"]})
    return {"value": value["value"], "forecast": bind(src), "native": bind(path), "frames": expected,
            **({"groups": 225, "stage1": value["stage1"], "stage2": value["stage2"]} if kind == "navhard" else {})}


def a_record(pullback):
    if not pullback:
        d = read(READY / "human-same-anchor-ab/selected-transfer/frozen.json")
        s = d["NAVTEST_v1"]
        full = checked({"path": s["native_receipt"], "sha256": s["native_receipt_sha256"]})
        scored = native(full, d["name"], "v1")
        if scored["forecast"] != d["forecast"]:
            raise ValueError("Released base A forecast identity changed")
        return BASE_A, d["weights"], d["actor"], scored, 0.
    base = READY / "human-a-v1-hug-only"
    d = read(base / "v1-live-binding.json")
    final = read(checked(d["qualified_v1"]))
    key = final["name"]
    s = final["NAVTEST_v1"][key]
    full = checked({"path": s["native_receipt"], "sha256": s["native_receipt_sha256"]})
    scored = native(full, key, "v1")
    if final["full_nomination"] != PULLBACK_A or scored["forecast"] != d["complete_v1_pred"]:
        raise ValueError("The v1 pullback HUG model did not produce the exact qualified native output")
    return PULLBACK_A, d["readout_weights_unchanged"], d["actual_simulator_actor"], scored, .25


def a_narrow_record():
    location = TASK / "runtime/edge-external/human-a-narrow-margin"
    selection = read(location / "v1-accepted.json")
    arm = selection["pre_registered_selection"]
    if "human-six-" + arm != NARROW_A or (selection["scenes"], selection["recordings"]) != (12146, 44):
        raise ValueError("Only the sole exact narrow A qualified in the native held test")
    item = selection["physically_scored"][arm]
    ref = {"path": item["native_receipt"], "sha256": item["native_receipt_sha256"]}
    actual = native(checked(ref), arm, "v1")
    case = selection["selected_checkpoint"]
    if (actual["forecast"] != selection["new_predicted_commands"][arm]
            or read(checked(case))["readout"] != {"score_columns": ["v1"], "epsilon": 0., "alpha": 1/3}):
        raise ValueError("Narrow A changed selected numerical rule or exact native prediction")
    return NARROW_A, case, selection["selected_actor"], actual, 1/3


def a_window_record():
    location = READY / "human-v1-endpoint-transfer"
    scored = read(location / "v1-accepted.json")
    if scored["frozen_only_possible_HUG"] != WINDOW_A or (scored["scenes"], scored["impacts_recordings"]) != (12146, 44):
        raise ValueError("The sole exact time-window A did not qualify on the native v1 test")
    item = scored["scores"][WINDOW_A]
    ref = {"path": item["native_receipt"], "sha256": item["native_receipt_sha256"]}
    result = native(checked(ref), WINDOW_A, "v1")
    config = scored["model_policy"]
    if (result["forecast"] != item["prediction"] or read(checked(config))["readout"] != {
            "score_columns": ["v1"], "epsilon": .001, "alpha": .5, "keep_hard_endpoint": True}):
        raise ValueError("The time-window A changed its exact original observation or acted differently on native v1")
    return WINDOW_A, config, bind(Path(__file__).with_name("human_endpoint_actor.py")), result, .5


def b_record(version):
    if version in ("pullback-A", "narrow-A", "window-A"):
        arm = HARD_B
        location = READY / "human-v2-reactive-transfer"
        registered = read(location / "selection.json")["exact_roles"][arm]
        files = {"v1": registered["v1_receipt"], "v2": registered["v2_receipt"], "navhard": registered["NavHard_receipt"]}
        weights = registered["policy"]
        mode, name, alpha, program = "plain", "v2-e40-a00", 0., "human_v2_reactive_actor.py"
    elif version == "bounded-B":
        arm = BOUNDED_B
        location = READY / "human-b-bounded-interpolation"
        files = {p: row["native"] for p, row in read(location / "accepted.json")["all_signed_native"][arm].items()}
        weights = bind(location / "policies" / (arm + ".json"))
        mode, name, alpha, program = "bounded", arm, 1/3, "human_bounded_actor.py"
    else:
        arm = ENDPOINT_B
        location = READY / "human-b-endpoint-control"
        files = {p: row["native"] for p, row in read(location / "accepted.json")["fully_observed_native_metrics"][arm].items()}
        weights = bind(location / "policy.json")
        mode, name, alpha, program = "endpoint", arm, 1/3, "human_endpoint_actor.py"
    scored = {kind: native(checked(files[kind]), name, kind) for kind in ("v1", "v2", "navhard")}
    if scored["v1"]["forecast"] != scored["v2"]["forecast"]:
        raise ValueError("B must issue the same exact total set of NAVTEST commands on both protocols")
    return arm, weights, bind(Path(__file__).with_name(program)), scored, alpha, mode


def hug_record(arm, weights, actor):
    loc = HUG / arm / "full"
    receipt = loc / "complete.json"
    protocol = loc / "protocol.json"
    actual = read(receipt)
    signed = read(protocol)["models"][arm]
    if ((actual["arm"], actual["controller"], actual["scenes"], actual["reconstructions"], actual["devices"]) !=
            (arm, "corrected_heading_v1", 436, 81, 16) or actual["protocol_sha256"] != bind(protocol)["sha256"]
            or signed["weights_sha256"] != weights["sha256"] or signed["plugin_sha256"] != actor["sha256"]):
        raise ValueError("The role cannot inherit another actor's closed-loop results")
    return {"same_role_HUG": bind(receipt), "protocol": bind(protocol), "HD": actual["scores"]["hdscore"],
            "scenes": 436, "reconstructions": 81}


def waymo(arm, weights, actor):
    home = WOD / arm
    fixed = read(home / "freeze.json")
    accepted = home / "dlc/accepted.json"
    document = read(accepted)
    subsets = {k: document["results"][k] for k in ("paired", "complete_history_only")}
    if (document["arm"] != arm or tuple(subsets[k]["count"] for k in subsets) != (479, 478)
            or fixed["weights"]["sha256"] != weights["sha256"] or fixed["program"]["sha256"] != actor["sha256"]):
        raise ValueError("Waymo input, selected measure or evaluated exact actor changed")
    forecast = checked(document["predictions"])
    feature_map = read(forecast)["paired_feature_manifest"]
    checked(feature_map)
    return {"native": bind(accepted), "forecast": bind(forecast), "features": feature_map,
            "479_RFS": subsets["paired"]["rfs_overall"], "478_RFS": subsets["complete_history_only"]["rfs_overall"]}


def freeze(version):
    if version in ("narrow-A", "window-A"):
        a, aw, ap, av, alpha_a = {"narrow-A": a_narrow_record, "window-A": a_window_record}[version]()
    else:
        a, aw, ap, av, alpha_a = a_record(version == "pullback-A")
    b, bw, bp, bv, alpha_b, mode = b_record(version)
    notes = {role: {"exact_policy": w, "actual_simulator_actor": p,
              "HUGSIM": hug_record(arm, w, p)} for role, arm, w, p in (("A", a, aw, ap), ("B", b, bw, bp))}
    which = "A" if version in ("pullback-A", "narrow-A", "window-A") else "B"
    if (av["value"] < 94. or bv["v2"]["value"] < 92. or bv["navhard"]["value"] < 45.
            or notes[which]["HUGSIM"]["HD"] < .45):
        raise ValueError("Do not mint a final release unless its exact A/B actors genuinely cover all targets")
    assets = read(ORIGINAL / "shared-models.json")["numeric_assets"]
    roles = {"A": a, "B": b}
    readouts = {"A": {"score_columns": ["v1"], "epsilon": 0. if version == "narrow-A" else .001, "alpha": alpha_a},
                "B": {"score_columns": ["v2"], "epsilon": .004, "alpha": alpha_b}}
    notes["A"]["NAVTEST_v1"] = av
    notes["B"]["NAVTEST_v1"] = bv["v1"]
    notes["B"]["NAVTEST_v2"] = bv["v2"]
    notes["B"]["NavHard"] = bv["navhard"]
    for role, arm, w, p in (("A", a, aw, ap), ("B", b, bw, bp)):
        notes[role]["Waymo"] = waymo(arm, w, p)
    if notes["A"]["Waymo"]["features"] != notes["B"]["Waymo"]["features"]:
        raise ValueError("Both Waymo roles must traverse the same canonical real feature roster")
    home = package(version)
    home.mkdir(parents=True, exist_ok=True)
    predict = home / "predict.py"
    implementation = WINDOW_RUNTIME if version == "window-A" else ACTOR
    if predict.is_file() and predict.read_bytes() != implementation.read_bytes():
        raise ValueError("Changed final deployment entry")
    if not predict.is_file():
        predict.write_bytes(implementation.read_bytes())
    source_programs = {"common forward": bind(ORIGINAL / "run_shared.py")}
    if mode != "plain":
        source_programs[mode] = bp
    if version == "window-A":
        source_programs.update({"time taper": ap, "shared interface": bind(ACTOR)})
        mode = "endpoint-a"
    model = {"roles": roles, "readouts": readouts, "numeric_assets": assets, "shared_rule": mode,
             "rule_settings": {"radius_m": .25} if mode == "bounded" else {}, "programs": source_programs}
    unchanged(home / "models.json", model)
    unchanged(home / "native-evidence.json", {"roles": notes, "HUG_qualified_role": which,
              "model_config": bind(home / "models.json"), "predictor": bind(predict), "only_two_roles": True,
              "B_alone_supplies_both_ePDMS_protocols": True})
    return model, notes


def run_block(home, split, denied, members):
    torch.set_num_threads(1)
    entry = load_module("final_actor_" + home.name.replace("-", "_"), home / "predict.py")
    mdl = read(home / "models.json")
    if split != "WOD":
        index, _, source = inputs(split)
    roles = ("B",) if split == "NAVHARD" else ("A", "B")
    values = np.empty((len(members), len(roles), 8, 3), np.float32)
    contexts = blocked_open(denied)
    with torch.inference_mode(), contexts[0], contexts[1]:
        current = entry.Forward(mdl)
        if split == "WOD":
            for i, path in enumerate(members):
                with np.load(path, allow_pickle=False) as f:
                    args = tuple(torch.from_numpy(f[k])[None] for k in ("z", "query", "aux"))
                case = current(*args, roles=roles)
                values[i] = torch.cat(tuple(case[r] for r in roles)).numpy()
        else:
            for start in range(0, len(members), 32):
                rows = members[start:start + 32]
                data = index.gather(rows)
                state = torch.from_numpy(np.array(source[rows], copy=True))
                for i in range(len(rows)):
                    args = data["z"][i:i + 1], data["query"][i:i + 1], state[i:i + 1]
                    case = current(*args, roles=roles)
                    values[start + i] = torch.cat(tuple(case[r] for r in roles)).numpy()
    return values


def verify(version, split):
    home = package(version)
    model, sources = freeze(version)
    verify_population(home, split, model, sources)


def verify_population(home, split, model, sources):
    roles = ("B",) if split == "NAVHARD" else ("A", "B")
    names = {"TEST": "NAVTEST_v1", "NAVHARD": "NavHard", "WOD": "Waymo"}
    reference = {key: sources[key][names[split]] for key in roles}
    forecasts = {key: read(checked(reference[key]["forecast"])) for key in roles}
    if split == "WOD":
        dictionary = read(checked(reference["A"]["features"]))["frames"]
        tokens = np.asarray(sorted(dictionary))
        stamps = [checked(dictionary[token]["feature"]) for token in tokens]
        members = np.asarray(list(map(str, stamps)))
        forecasts = {key: v["trajectories"] for key, v in forecasts.items()}
        count = 479
    else:
        idx, tokens, _ = inputs(split)
        members = np.argsort(idx.coordinates[:, 0], kind="stable")
        count = 5912 if split == "NAVHARD" else 12146
    if len(set(tokens)) != count or any(set(tokens) != set(this) for this in forecasts.values()):
        raise ValueError("The real external observation roster changed")
    denied = forbidden() | {checked(value[ref]) for value in reference.values() for ref in ("native", "forecast")}
    denied.update(checked(value["exact_policy"]) for value in sources.values())
    split_count = 8
    parts = np.array_split(members, split_count)
    with ProcessPoolExecutor(max_workers=len(parts), mp_context=multiprocessing.get_context("spawn")) as pool:
        emitted = np.concatenate(list(pool.map(partial(run_block, home, split, denied), parts)))
    if split != "WOD":
        emitted = emitted[np.argsort(members)]
    verification = {}
    for i, role in enumerate(roles):
        physical = np.ascontiguousarray(emitted[:, i])
        recorded = np.array([forecasts[role][token] for token in tokens], np.float32)
        diff = (physical.view(np.uint32) != recorded.view(np.uint32)).any(axis=(1, 2))
        if diff.any():
            raise ValueError(f"Runtime output differs on {int(diff.sum())} true observations for {model['roles'][role]}")
        verification[role] = {"changed_commands": 0, "max_abs_m_or_rad": 0., "command_bytes_sha256": sha256(physical.tobytes()).hexdigest(),
                              "exact_original_native_forecast": reference[role]["forecast"]}
    unchanged(home / ("parity-" + split.lower() + ".json"), {"real_observations": count, "roles": verification,
              "numeric_program": bind(home / "predict.py"), "config": bind(home / "models.json"),
              "denied_historical_drivor_and_eval_artifacts": len(denied)})
    print(home.name, split, count, tuple(verification), "all bitwise", flush=True)


def accept(version):
    model, roles = freeze(version)
    home = package(version)
    files = {}
    for split, count in (("test", 12146), ("navhard", 5912), ("wod", 479)):
        p = home / ("parity-" + split + ".json")
        result = read(p)
        wanted = {"B"} if split == "navhard" else {"A", "B"}
        if result["real_observations"] != count or set(result["roles"]) != wanted or result["config"] != bind(home / "models.json"):
            raise ValueError("Required independent deployment replay is missing")
        files[split] = bind(p)
    exact_model = home / "exact-model-evidence.json"
    closure = "A" if version in ("pullback-A", "narrow-A", "window-A") else "B"
    official = {"A": {"model": model["roles"]["A"], "NAVTEST_v1": roles["A"]["NAVTEST_v1"], "HUG_primary": roles["A"]["HUGSIM"],
                      "Waymo_native": roles["A"]["Waymo"]["native"], "Waymo_RFS": roles["A"]["Waymo"]["479_RFS"]},
                "B": {"model": model["roles"]["B"], "native": {"v1": roles["B"]["NAVTEST_v1"], "v2": roles["B"]["NAVTEST_v2"],
                      "navhard": roles["B"]["NavHard"]}, "HUG": roles["B"]["HUGSIM"], "Waymo": roles["B"]["Waymo"]}}
    unchanged(exact_model, {"models": bind(home / "models.json"), "predictor": bind(home / "predict.py"), "production_role_count": 2,
              "native_identity": bind(home / "native-evidence.json"), "roles": model["roles"], "official": official,
              "acceptance": {"A_stretch_PDMS_94": True, "B_v2_92_and_NavHard_45": True, "HUG_actor": closure},
              "numeric_proof": {"verified_full_independent_replays": files}})
    unchanged(home / "independent-all-model-parity.json", {"sealed_exact_model": bind(exact_model), "proofs": files,
              "actual_role_replays": {"NAVTEST": "A+B all 12,146", "NavHard": "B all 5,912", "Waymo": "A+B all 479"},
              "exact_same_original_native_outputs": True})
    doc = f"""# Shared-human A/B action-head release

Both roles use one frozen G2 backbone output, six frozen generators with 64 proposals each and the same three NAVTRAIN human-trajectory BC reference heads. `models.json` gives the two fixed scoring and readout settings. The deployment code loads the original weights in place. No target data, evaluation receipts or DrivoR head are needed during inference.

| Role | Exact model | PDMS v1 | ePDMS v2 | Two-stage NavHard | HUGSIM HD | Waymo RFS |
|---|---|---:|---:|---:|---:|---:|
| A | `{model['roles']['A']}` | {roles['A']['NAVTEST_v1']['value']:.6f} | — | — | {roles['A']['HUGSIM']['HD']:.6f} | {roles['A']['Waymo']['479_RFS']:.6f} |
| B | `{model['roles']['B']}` | {roles['B']['NAVTEST_v1']['value']:.6f} | {roles['B']['NAVTEST_v2']['value']:.6f} | {roles['B']['NavHard']['value']:.6f} | {roles['B']['HUGSIM']['HD']:.6f} | {roles['B']['Waymo']['479_RFS']:.6f} |

Run `python -B predict.py A causal_features.npz poses.npz` or change the role argument to `B`. The NPZ input stores `z[N,132,2048]`, `query[N,2048]` and `aux[N,24]` from the frozen G2 observation pipeline. The result stores `poses[N,8,3]` as vehicle-frame x/y metres and heading radians, sampled at 0.5 s increments through 4 s.

`exact-model-evidence.json` binds the native receipts and independent bitwise replay on all 12,146 NAVTEST inputs for each role, 5,912 NavHard requests for B, and 479 annotated Waymo frames for both. The Waymo evaluator uses the fixed common 4 s to 5 s extension. HUGSIM uses 436 scenes and 81 reconstructions under `corrected_heading_v1`. The fully fixed A and B were explored using NAVSIM outcomes and earlier simulation diagnostics.
"""
    p = home / "README.md"
    if p.is_file() and p.read_text() != doc:
        raise ValueError("Frozen release documentation changed")
    if not p.is_file():
        p.write_text(doc)
    print(home, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("bounded-B", "endpoint-B", "pullback-A", "narrow-A", "window-A"))
    parser.add_argument("stage", choices=("freeze", "TEST", "NAVHARD", "WOD", "accept"))
    a = parser.parse_args()
    if a.stage in ("freeze", "accept"):
        {"freeze": freeze, "accept": accept}[a.stage](a.version)
    else:
        verify(a.version, a.stage)
