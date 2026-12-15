"""Physically score the three frozen limited pullback versions of the reactive human B."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from anchor_explore import TASK, digest, read, unchanged, validated_score
from bc_expand import array, atomic_file, bind
import human_anchor_alpha as pairing
from human_bounded_actor import BoundedForward, Readout, V2ScoreOnly
from human_navhard_columns import SOURCE, data, score_source_commands
from human_v2_reactive import HOME as ORIGINAL, score_paths
from human_v2_reactive_paired import A, B, FIXED, encoded, verify_per_scene
from navhard_selector_fit import intervals

HOME = TASK / "runtime/edge-target-explore/human-b-bounded-interpolation"
PLAN = TASK / "research/edge-human-b-bounded-interpolation.md"
PACKAGE = TASK / "delivery/edge-g2-ab-human"
ACTOR = Path(__file__).with_name("human_bounded_actor.py")
LOCK = HOME / "frozen.json"
OLD_THIRD = "human-v2-e40-a33"
FIXED_PULL = "human-v2-e40-a08"
CAP25 = "human-v2-e40-r25"
CAP75 = "human-v2-e40-r75"
V2WIN = "v2-score-only-six-mean"
ORDER = (FIXED, OLD_THIRD, FIXED_PULL, CAP25, CAP75, A, B, V2WIN)
CONTROLS = (FIXED, OLD_THIRD, A, B)
ARMS = (FIXED_PULL, CAP25, CAP75)
NEW = (*ARMS, V2WIN)
PRIORITY = (CAP75, CAP25, FIXED_PULL)
CAPS = (.25, .75)
SIZE = {"B": 256, "C": 256, "TEST": 12146, "NAVHARD": 5912}


def prepare():
    HOME.mkdir(exist_ok=True, parents=True)
    released = read(PACKAGE / "shared-models.json")
    source = {s: bind(SOURCE / s / "forecasts.json") for s in ("B", "C")}
    groups = [read(TASK / source[s]["path"])["population"] for s in source]
    if (any(len(g["tokens"]) != 256 or len(set(g["tokens"])) != 256 for g in groups)
            or set(groups[0]["sessions"]) & set(groups[1]["sessions"])):
        raise ValueError("Changed original recording-disjoint source review")
    rules = {FIXED_PULL: {"score_columns": ["v2"], "epsilon": .004, "alpha": 1/12, "rho": None}}
    rules.update({name: {"score_columns": ["v2"], "epsilon": .004, "alpha": 1/3, "rho": cap}
                  for name, cap in zip((CAP25, CAP75), CAPS, strict=True)})
    previous = encoded(read(ORIGINAL / "hard-v2-accepted.json"), read(ORIGINAL / "selection.json"))
    frozen = {"plan": bind(PLAN), "code": bind(Path(__file__)), "actor": bind(ACTOR), "numeric_assets": released["numeric_assets"],
              "old_shared_actor": bind(PACKAGE / "run_shared.py"), "original_release_readouts": released["readout"],
              "fixed_new_actors": rules, "frozen_hard_basis": {"score_columns": ["v2"], "epsilon": .004, "alpha": 0.},
              "paired_controls": {k: previous[k] for k in CONTROLS}, "source_rosters": source, "conditional_HUG_priority": list(PRIORITY),
              "float_roundoff_max_2e_5_m": True, "no_HUG_if_hard_hits_0_45": True, "no_replacement_A_from_this_trial": True,
              "score_only_control": {"arm": V2WIN, "independent_v2_argmax_per_head": True,
                                     "three_shared_human_BC_reference_still_computed": True,
                                     "not_eligible_for_HUG_or_deployment": True}}
    unchanged(LOCK, frozen)
    for arm in ARMS:
        unchanged(HOME / "policies" / (arm+".json"), {"numeric_assets": frozen["numeric_assets"], "readout": rules[arm],
                  "full_preregistration": bind(LOCK)})
    return frozen


def fixed_material(config):
    old = config["original_release_readouts"]
    return (Readout(("v2",), .004, 1/3), Readout(("v2",), .004, 1/12),
            *(Readout(tuple(old[k]["score_columns"]), old[k]["epsilon"], old[k]["alpha"]) for k in ("A", "B")), V2ScoreOnly())


def pack(actor, inputs, fixed):
    native, cap, journal = actor.bank(*inputs, fixed=fixed, caps=CAPS)
    return torch.cat((*native[:3], *(cap[k] for k in CAPS), *native[3:])).numpy(), np.stack([journal[k][0] for k in CAPS])


def fixed_forecast(config, arm, kind):
    info = config["paired_controls"][arm][kind]
    path = TASK / info["path"]
    if bind(path) != info:
        raise ValueError("Existing exact native identity changed")
    doc = read(path)
    output = doc["predictions"][arm]
    forecast = Path(output["file"])
    if digest(forecast) != output["sha256"]:
        raise ValueError("The reused actual signed commands changed")
    return bind(forecast), read(forecast)


def engine():
    fixed = prepare()
    fixture = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    torch.set_num_threads(1)
    actor = BoundedForward(fixed["numeric_assets"])
    truth = {arm: fixed_forecast(fixed, arm, "v1")[1] for arm in CONTROLS}
    spans = []
    with np.load(fixture, allow_pickle=False) as v:
        n = v["tokens"].tolist()
        z, q, h = [torch.from_numpy(v[k]) for k in ("z", "query", "aux")]
        for row, key in enumerate(n):
            inp = (z[row:row+1], q[row:row+1], h[row:row+1])
            visits, stats = pack(actor, inp, fixed_material(fixed))
            spans.append(stats)
            for arm, expected in truth.items():
                if not np.array_equal(visits[ORDER.index(arm)].view(np.uint32), np.asarray(expected[key], np.float32).view(np.uint32)):
                    raise ValueError("Hard, original third, or existing A/B commands did not reproduce exactly")
            plain, unlimited, _ = actor.bank(*inp, fixed=(Readout(("v2",), .004, 1/3),), caps=(np.inf,))
            if not np.array_equal(plain[1].numpy().view(np.uint32), unlimited[np.inf].numpy().view(np.uint32)):
                raise ValueError("The bounded arithmetic at no limit must be bitwise equal to original interpolation")
    stats = np.stack(spans)
    unchanged(HOME / "engineering.json", {"observed_frozen_inputs": len(n), "real_NAVTEST_fixture": bind(fixture),
              "four_control_outputs_bitwise": list(CONTROLS), "bound_implementation_unlimited_bitwise": True,
              "maximum_actual_moves_m": {str(c): float(stats[:, i, 2].max()) for i, c in enumerate(CAPS)}})
    print(len(n), flush=True)


def part(role, ids):
    torch.set_num_threads(1)
    storage, _, state = data(role)
    frozen = read(LOCK)
    actor = BoundedForward(frozen["numeric_assets"])
    rules = fixed_material(frozen)
    outputs = np.zeros((len(ids), len(ORDER), 8, 3), np.float32)
    measure = np.zeros((len(ids), 2, 3), np.float64)
    for start in range(0, len(ids), 32):
        selected = ids[start:start+32]
        source = storage.gather(selected)
        aux = torch.from_numpy(np.asarray(state[selected]).copy())
        for k in range(len(selected)):
            inp = (source["z"][k:k+1], source["query"][k:k+1], aux[k:k+1])
            outputs[start+k], measure[start+k] = pack(actor, inp, rules)
    return outputs, measure


def export(role):
    frozen = prepare()
    index, lookup, _ = data(role)
    map_index = {key: i for i, key in enumerate(lookup)}
    source = role in ("B", "C")
    if not source and not gate():
        return
    roster = read(SOURCE / role / "forecasts.json")["population"] if source else {"tokens": lookup.tolist()}
    tokens = roster["tokens"]
    chosen = np.asarray([map_index[t] for t in tokens])
    if len(set(tokens)) != SIZE[role]:
        raise ValueError("Incomplete distinct frozen causal observations")
    sort = np.argsort(index.coordinates[chosen, 0], kind="stable")
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(partial(part, role), [chosen[g] for g in np.array_split(sort, 8)]))
    undo = np.argsort(sort)
    poses = np.concatenate([p[0] for p in rows])[undo]
    stats = np.concatenate([p[1] for p in rows])[undo]
    if not np.isfinite(poses).all() or not np.isfinite(stats).all():
        raise ValueError("Factual whole motion or distance is nonfinite")
    home = HOME / role
    files = {}
    for arm in NEW:
        p = home / (arm + ".json")
        unchanged(p, dict(zip(tokens, poses[:, ORDER.index(arm)].tolist(), strict=True)))
        files[arm] = bind(p)
    telemetry = home / "measured-limits.npz"
    atomic_file(telemetry, lambda f: np.savez(f, tokens=tokens, caps=CAPS, distance_beta_actual=stats))
    motion = {}
    for arm in ARMS:
        difference = np.linalg.norm(poses[:, ORDER.index(arm), :, :2]-poses[:, 0, :, :2], axis=-1).max(-1)
        motion[arm] = {"more_than_1cm": int((difference > .01).sum()), "maximum_m": float(difference.max())}
    summary = {"frame_count": len(tokens), "actual_predictions": files, "paired_limits": bind(telemetry),
               "motion_from_hard": motion, "distance_controls": {str(c): {"fraction_capped": float((stats[:, i, 1] < np.float32(1/3)).mean()),
                                                                        "median_beta": float(np.median(stats[:, i, 1])),
                                                                        "actual_delta_m_max": float(stats[:, i, 2].max())}
                                                                for i,c in enumerate(CAPS)}}
    if source:
        source_file = home / "source-poses.npz"
        atomic_file(source_file, lambda f: np.savez(f, tokens=tokens, actual=poses, names=ORDER))
        summary.update({"source_commands": bind(source_file), "recordings": roster["sessions"]})
    else:
        phase = "v1" if role == "TEST" else "navhard"
        native_controls = {}
        for arm in CONTROLS:
            ref, by_token = fixed_forecast(frozen, arm, phase)
            expected = np.asarray([by_token[key] for key in tokens], np.float32)
            if not np.array_equal(expected.view(np.uint32), poses[:, ORDER.index(arm)].view(np.uint32)):
                raise ValueError(f"Same common actor changed the previous {arm} complete outcome")
            native_controls[arm] = ref
        summary["four_complete_previous_controls_same_bits"] = native_controls
    unchanged(home / "export.json", summary)
    print(role, summary["motion_from_hard"], flush=True)


def source(role):
    p = HOME / role / "export.json"
    manifest = read(p)
    commands = TASK / manifest["source_commands"]["path"]
    if bind(commands) != manifest["source_commands"]:
        raise ValueError("Registered source trajectory changed")
    with np.load(commands, allow_pickle=False) as f:
        key, poses = f["tokens"].tolist(), f["actual"]
    value, idm, distinct, receipt = score_source_commands(p.parent, key, poses, workers=6)
    logs = np.asarray(manifest["recordings"])
    out = {arm: {"v1": float(value[:, i].mean()), "true_IDM_no_EC": float(idm[:, i].mean()),
                 "v1_minus_v2_hard": intervals(value[:, i]-value[:, 0], logs),
                 "IDM_minus_v2_hard": intervals(idm[:, i]-idm[:, 0], logs)}
           for i, arm in enumerate(ORDER)}
    unchanged(p.parent / "source-native.json", {"issued": bind(p), "native": receipt, "paired_estimates": out,
                                               "source_observations": len(key), "distinct_commands": int(sum(distinct))})


def gate():
    artifacts = {s: bind(HOME / s / "source-native.json") for s in ("B", "C")}
    moves = {s: read(HOME / s / "export.json")["motion_from_hard"] for s in artifacts}
    onward = any(results["more_than_1cm"] for moves_in_role in moves.values() for results in moves_in_role.values())
    unchanged(HOME / "source-accepted.json", {"native": artifacts, "motion": moves, "actual_source_movement": onward,
              "if_true_score_all_three_frozen_without_target_based_loading": True})
    return onward


def score(protocol):
    if not gate():
        return
    role = "NAVHARD" if protocol == "navhard" else "TEST"
    stage = HOME / role
    score_paths(role, protocol, stage / protocol, read(stage / "export.json")["actual_predictions"])


def report():
    if not gate():
        unchanged(HOME / "accepted.json", {"native_source": bind(HOME / "source-accepted.json"), "stop": True})
        return
    frozen = prepare()
    tokens = array("TEST", "token").astype(str)
    logs = array("TEST", "session").astype(str)
    if len(set(tokens)) != 12146 or len(set(logs)) != 44:
        raise ValueError("Different NAVTEST population")
    table = {arm: {} for arm in ORDER}
    paired = {}
    nav_path = {}
    for protocol in ("v1", "v2", "navhard"):
        role = "NAVHARD" if protocol == "navhard" else "TEST"
        where = HOME / role
        predicted = read(where / "export.json")["actual_predictions"]
        matrix = {}
        for name in ORDER:
            mark = frozen["paired_controls"][name][protocol] if name in CONTROLS else bind(where / protocol / "complete.json")
            receipt, summary, series, stamp = verify_per_scene(mark, name, protocol)
            command = receipt["predictions"][name]
            if name in NEW and command["sha256"] != predicted[name]["sha256"]:
                raise ValueError("The same complete physical forecast did not receive official metrics")
            count = receipt["scenes"]
            if (count != SIZE[role] or (protocol == "v2" and summary["metric_counts"]["two_frame_extended_comfort"] != 10040)
                    or (protocol == "navhard" and receipt["groups"] != 225)):
                raise ValueError("Official population or EC mismatch")
            table[name][protocol] = {k: summary[k] for k in ("value", "stage1", "stage2") if k in summary}
            table[name][protocol].update({"forecast_sha256": command["sha256"], "native": mark, "actual_per_request": stamp})
            if protocol == "navhard":
                nav_path[name] = TASK / mark["path"]
                continue
            val = series.loc[tokens, "score"].to_numpy() * 100
            if not np.isclose(val.mean(), summary["value"], atol=1e-8, rtol=0):
                raise ValueError("Actual NAVTEST requests did not reproduce the official point estimate")
            matrix[name] = val
        if protocol != "navhard":
            paired[protocol] = {arm: {control: intervals(matrix[arm] - matrix[control], logs)
                                     for control in (*CONTROLS, V2WIN) if control != arm} for arm in (*ARMS, FIXED)}
    grouping.ENDPOINTS = CONTROLS
    grouping.MIDDLE = ARMS
    paired["navhard"] = grouping.paired_navhard(nav_path)
    if any(v["v1"]["forecast_sha256"] != v["v2"]["forecast_sha256"] for v in table.values()):
        raise ValueError("The native v1 and v2 point to different physical forecasts")
    qualified = [name for name in PRIORITY if table[name]["v2"]["value"] >= 92 and table[name]["navhard"]["value"] >= 45]
    unchanged(HOME / "accepted.json", {"registered": bind(LOCK), "source": bind(HOME / "source-accepted.json"),
              "all_signed_native": table, "matched_NAVTEST44_NavHard34": paired,
              "same_B_both_native_qualified": qualified, "first_HUG_only_if_hard_below_0_45": next(iter(qualified), None),
              "fixed_target_trials": 3, "compute_matched_rank_only_control_trials": 1,
              "score_only_among_eligible_choices": False, "current_A_unchanged": True, "still_no_final_B_switch": True})
    print(qualified, {n:[row[k]["value"] for k in ("v1","v2","navhard")] for n,row in table.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "export", "source", "gate", "score", "report"))
    parser.add_argument("--role", choices=tuple(SIZE))
    parser.add_argument("--protocol", choices=("v1", "v2", "navhard"))
    args = parser.parse_args()
    if args.action in ("smoke", "gate", "report"):
        {"smoke": engine, "gate": gate, "report": report}[args.action]()
    elif args.action == "score":
        score(args.protocol)
    else:
        {"export": export, "source": source}[args.action](args.role)
