"""Native tests of the single endpoint-fixed B and its exact 450-frame branch weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import array, atomic_file, bind
from human_bounded_interpolation import HOME as BOUNDED
from human_endpoint_actor import EndpointForward, TAPER, TIMES, tapered
from human_v2_reactive import HOME as PRIOR, score_paths
from human_v2_reactive_paired import A, B, FIXED, encoded, verify_per_scene
from navhard_a_search import inputs
from navhard_selector_fit import intervals

HOME = TASK / "runtime/edge-target-explore/human-b-endpoint-control"
LOCK = HOME / "frozen.json"
PLAN = TASK / "research/edge-human-b-endpoint-control.md"
ACTOR = Path(__file__).with_name("human_endpoint_actor.py")
PACKAGE = TASK / "delivery/edge-g2-ab-human"
EXPECTED = {"TEST": 12146, "NAVHARD": 5912}
SOFT = "human-v2-e40-a33"
NAME = "human-v2-e40-endpoint-fixed"


def prepare():
    release = read(PACKAGE / "shared-models.json")
    earlier = read(PRIOR / "selection.json")
    receipts = encoded(read(PRIOR / "hard-v2-accepted.json"), earlier)
    rule = {"score_columns": ["v2"], "epsilon": .004, "alpha": 1/3, "keep_hard_endpoint": True}
    frozen = {"protocol": bind(PLAN), "program": bind(Path(__file__)), "actor": bind(ACTOR),
              "same_numeric_assets": release["numeric_assets"], "base_input": bind(PRIOR / "selection.json"),
              "new_rule": rule, "existing_A_rule": release["readout"]["A"],
              "controls": {k: receipts[k] for k in (A, B, FIXED, SOFT)},
              "unchanged_original_step_seconds": (4.*TIMES).tolist(), "fixed_step_weights": TAPER.tolist(),
              "only_frozen_endpoint_control": True, "HUG_after_hard_and_optional_bounded_only": True}
    unchanged(LOCK, frozen)
    unchanged(HOME / "policy.json", {"numeric_assets": release["numeric_assets"], "readout": rule, "study": bind(LOCK)})
    return frozen


def command_file(freeze, name, protocol):
    authority = freeze["controls"][name][protocol]
    native = TASK / authority["path"]
    if bind(native) != authority:
        raise ValueError("Changed previously issued benchmark prediction receipt")
    official = read(native)
    issued = official["predictions"][name]
    p = Path(issued["file"])
    if digest(p) != issued["sha256"]:
        raise ValueError("Already evaluated physical commands changed after formal scoring")
    return p


def offline(split):
    lock = prepare()
    protocol = "v1" if split == "TEST" else "navhard"
    hard_file, soft_file = [command_file(lock, a, protocol) for a in (FIXED, SOFT)]
    hard, soft = read(hard_file), read(soft_file)
    keys = sorted(hard)
    if set(soft) != set(keys) or len(keys) != EXPECTED[split]:
        raise ValueError("Previously exact controls did not share the same evaluation observations")
    h, b = (np.asarray([value[k] for k in keys], np.float32) for value in (hard, soft))
    command = tapered(h, b)
    if not np.array_equal(command[:, -1].view(np.uint32), h[:, -1].view(np.uint32)):
        raise ValueError("Last pose is not bitwise equal to the issued hard physical command")
    predicted = HOME / split / (NAME + ".json")
    unchanged(predicted, dict(zip(keys, command.tolist(), strict=True)))
    metrics = np.linalg.norm(command[..., :2] - h[..., :2], axis=-1).max(1)
    unchanged(HOME / split / "forecast.json", {"actual": bind(predicted), "matched_hard": bind(hard_file),
              "matched_original_one_third": bind(soft_file), "observations": len(keys),
              "same_terminal_pose_every_input_bitwise": True, "whole_path_moves_over_1cm": int((metrics > .01).sum()),
              "actual_max_displacement_m": float(metrics.max())})
    print(split, len(keys), float(metrics.max()), flush=True)


def smoke():
    c = prepare()
    fixture = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    actor = EndpointForward(c["same_numeric_assets"])
    torch.set_num_threads(1)
    test = {k: read(command_file(c, k, "v1")) for k in (A, B, FIXED, SOFT)}
    original_a = c["existing_A_rule"]
    new = c["new_rule"]
    old_b = read(PACKAGE / "shared-models.json")["readout"]["B"]
    def evaluate(z, q, h, known, with_soft):
        original = actor(z, q, h, **original_a).numpy()[0]
        installed_b = actor(z, q, h, **old_b, keep_hard_endpoint=False).numpy()[0]
        no_taper = actor(z, q, h, **{**new, "keep_hard_endpoint": False}).numpy()[0]
        fixed = actor(z, q, h, **{**new, "alpha": 0.}).numpy()[0]
        command = actor(z, q, h, **new).numpy()[0]
        for name, actual in zip((A, B, FIXED), (original, installed_b, fixed), strict=True):
            if not np.array_equal(actual.view(np.uint32), np.asarray(known[name], np.float32).view(np.uint32)):
                raise ValueError("Original A, original B, or hard B differs on preserved real commands")
        if with_soft and not np.array_equal(no_taper.view(np.uint32), np.asarray(known[SOFT], np.float32).view(np.uint32)):
            raise ValueError("Constant-one control changed the existing v2 1/3 command")
        expected = tapered(fixed, no_taper)
        if not np.array_equal(command.view(np.uint32), expected.view(np.uint32)):
            raise ValueError("Online endpoint actor does not reproduce the exact offline composition")
    with np.load(fixture, allow_pickle=False) as f:
        x, q, h = [torch.from_numpy(f[k]) for k in ("z", "query", "aux")]
        tokens = f["tokens"].tolist()
        for i, key in enumerate(tokens):
            evaluate(x[i:i+1], q[i:i+1], h[i:i+1], {k: seq[key] for k,seq in test.items()}, True)
    delivery = read(PACKAGE / "evidence.json")
    waymo = {A: delivery["A"]["WOD"]["native"], B: delivery["B"]["actual_reused_historical_native"]["WOD"]["receipt"],
             FIXED: read(PRIOR / "WOD-hard-accepted.json")["native"]}
    body = {}
    manifest_info = None
    for arm, item in waymo.items():
        official = TASK / item["path"]
        if digest(official) != item["sha256"]:
            raise ValueError("Correct accepted Waymo reference identity changed")
        simulation = read(official)["predictions"]
        if digest(Path(simulation["path"])) != simulation["sha256"]:
            raise ValueError("Previously accepted Waymo benchmark commands changed")
        f = read(Path(simulation["path"]))
        body[arm] = f["trajectories"]
        if manifest_info is not None and f["paired_feature_manifest"] != manifest_info:
            raise ValueError("Waymo references do not share the same observation provenance")
        manifest_info = f["paired_feature_manifest"]
    waves = read(Path(manifest_info["path"]))["frames"]
    keys = sorted(waves)[::61][:8]
    for key in keys:
        raw = Path(waves[key]["feature"]["path"])
        if digest(raw) != waves[key]["feature"]["sha256"]:
            raise ValueError("Waymo observation bytes changed")
        with np.load(raw, allow_pickle=False) as f:
            features = tuple(torch.from_numpy(f[k])[None] for k in ("z", "query", "aux"))
        evaluate(*features, {k: v[key] for k,v in body.items()}, False)
    unchanged(HOME / "engineering.json", {"NAVTEST_exact_samples": len(tokens), "Waymo_exact_samples": len(keys),
              "original_A_same_bits": True, "also_ran_original_B_and_constant_one_control": True, "same_online_and_offline": True})
    print(len(tokens), len(keys), flush=True)


def live_part(split, ids):
    torch.set_num_threads(1)
    c = read(LOCK)
    index, _, state = inputs(split)
    actor = EndpointForward(c["same_numeric_assets"])
    live = np.empty((len(ids), 2, 8, 3), np.float32)
    for start in range(0, len(ids), 32):
        batch = ids[start:start+32]
        x = index.gather(batch)
        h = torch.from_numpy(np.asarray(state[batch]).copy())
        for i in range(len(batch)):
            observation = (x["z"][i:i+1], x["query"][i:i+1], h[i:i+1])
            live[start+i, 0] = actor(*observation, **c["new_rule"]).numpy()[0]
            live[start+i, 1] = actor(*observation, **c["existing_A_rule"]).numpy()[0]
    return live


def online(split):
    frozen = prepare()
    mapper, tokens, _ = inputs(split)
    index = np.argsort(mapper.coordinates[:, 0], kind="stable")
    with ProcessPoolExecutor(max_workers=9, mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = list(pool.map(partial(live_part, split), np.array_split(index, 9)))
    live = np.concatenate(parts)[np.argsort(index)]
    previous = read(HOME / split / "forecast.json")
    end = read(TASK / previous["actual"]["path"])
    previous_a = command_file(frozen, A, "v1" if split == "TEST" else "navhard")
    official_a = read(previous_a)
    for arm, values in enumerate((end, official_a)):
        orig = np.asarray([values[token] for token in tokens], np.float32)
        if not np.array_equal(live[:, arm].view(np.uint32), orig.view(np.uint32)):
            raise ValueError("The common causal endpoint actor did not reproduce full submitted B or original A commands")
    unchanged(HOME / split / "online-exact.json", {"frozen": bind(LOCK), "full_observations": len(tokens),
              "A_same_output_bitwise": bind(previous_a), "B_same_endpoint_offline_output_bitwise": previous["actual"],
              "issued_B_digest": hashlib.sha256(np.ascontiguousarray(live[:, 0]).tobytes()).hexdigest()})
    print(split, len(tokens), flush=True)


def source(role):
    p = BOUNDED / role / "export.json"
    old = read(p)
    commands = TASK / old["source_commands"]["path"]
    if bind(commands) != old["source_commands"]:
        raise ValueError("Original true source h/b bank changed")
    with np.load(commands, allow_pickle=False) as f:
        names = f["names"].tolist()
        tokens = f["tokens"].tolist()
        h, b = (f["actual"][:, names.index(k)] for k in (FIXED, SOFT))
    endpoint = tapered(h, b)
    triple = np.stack((h, b, endpoint), axis=1)
    if not np.array_equal(triple[:, 0, -1].view(np.uint32), triple[:, 2, -1].view(np.uint32)):
        raise ValueError("Source submitted last pose differs from hard")
    names = (FIXED, SOFT, NAME)
    path = HOME / "source" / role
    path.mkdir(exist_ok=True,parents=True)
    v1, idm, unique, native = score_source_commands(path, tokens, triple, workers=5)
    logs = np.asarray(old["recordings"])
    changes = {}
    for i, name in enumerate(names):
        motion = triple[:, i]
        velocity = np.diff(motion[..., :2], axis=1) / .5
        accel = np.diff(velocity, axis=1) / .5
        yaw = np.diff(motion[..., 2], axis=1)
        yaw = np.abs(np.arctan2(np.sin(yaw), np.cos(yaw))) / .5
        step = np.linalg.norm(motion[..., :2]-triple[:, 0, :, :2], axis=-1).max(1)
        qs = [.5, .95, 1.]
        changes[name] = {"full_native_v1": float(v1[:, i].mean()), "IDM_noEC": float(idm[:, i].mean()),
                         "IDM_minus_hard": intervals(idm[:, i]-idm[:, 0], logs), "v1_minus_hard": intervals(v1[:, i]-v1[:, 0], logs),
                         "max_step_move_from_hard_m_q50_q95_q100": np.quantile(step, qs).tolist(),
                         "max_speed_mps_q50_q95_q100": np.quantile(np.linalg.norm(velocity,axis=-1).max(1), qs).tolist(),
                         "max_acceleration_mps2_q50_q95_q100": np.quantile(np.linalg.norm(accel,axis=-1).max(1), qs).tolist(),
                         "max_heading_rate_rps_q50_q95_q100": np.quantile(yaw.max(1), qs).tolist()}
    unchanged(path / "accepted.json", {"recordings": len(set(logs)), "scenes": len(tokens), "exact_original_poses": bind(commands),
              "native": native, "results": changes, "distinct_physical_trajectories": sum(unique)})
    print(role, len(tokens), flush=True)


def score(protocol):
    split = "NAVHARD" if protocol == "navhard" else "TEST"
    path = HOME / split
    accepted = read(path / "online-exact.json")
    same = read(path / "forecast.json")["actual"]
    if accepted["B_same_endpoint_offline_output_bitwise"] != same:
        raise ValueError("Official scorer input did not match exact current-observation predictions")
    score_paths(split, protocol, path / protocol, {NAME: same})


def branches(tables):
    from official import BINDING, HARD_MAPPING, load_cohort, load_mapping

    lookup = load_cohort(BINDING.read_bytes(), "NAVHARD")
    linked = load_mapping(HARD_MAPPING.read_bytes(), lookup, lookup)
    first_tokens, followers, offsets, saved = [], [], [0], []
    logs = []
    parts = []
    max_weight = 0.
    changed = 0
    for first_pair, downstream in linked.items():
        logs.append(str(tables[FIXED].loc[first_pair[0], "log_name"]).rsplit("_", 2)[0])
        group = []
        for parent, candidate_frames in zip(first_pair, zip(*downstream, strict=True), strict=True):
            children = list(candidate_frames)
            follow_rows = [tables[arm].loc[children] for arm in (FIXED, NAME)]
            raw_h, raw_r = [x["weight"].to_numpy(dtype=np.float64) for x in follow_rows]
            old, current = raw_h/raw_h.sum(), raw_r/raw_r.sum()
            if not np.isfinite(current).all() or not np.isfinite(old).all():
                raise ValueError("Missing native near-term branch weights")
            max_weight = max(max_weight, float(np.abs(old-current).max()))
            changed += int((old.view(np.uint64) != current.view(np.uint64)).any())
            first_tokens.append(parent)
            followers += children
            offsets.append(len(followers))
            saved.append(np.column_stack((raw_h, raw_r, old, current)))
            tail_h, tail_r = [x["score"].to_numpy(dtype=np.float64) for x in follow_rows]
            front_h, front_r = [float(tables[k].loc[parent, "score"]) for k in (FIXED, NAME)]
            second_h, second_r = old @ tail_h, current @ tail_r
            front = (front_r-front_h)*(second_h+second_r)/2
            reward = (front_r+front_h)/2 * (((old+current)/2) @ (tail_r-tail_h))
            weight = (front_r+front_h)/2 * (((tail_h+tail_r)/2) @ (current-old))
            overall = front_r*second_r - front_h*second_h
            if not np.isclose(front+reward+weight, overall, atol=2e-15, rtol=0):
                raise ValueError("The native group difference does not match its exact accounting")
            group.append((overall, front, reward, weight, front_r-front_h, second_r-second_h))
        parts.append(np.asarray(group).mean(0))
    if len(first_tokens) != 450 or len(followers) != 5462 or len(set(logs)) != 34:
        raise ValueError("Expected two first-stage and all actual linked requests, with 34 source recordings")
    archive = HOME / "branch-weights-450.npz"
    packed = np.concatenate(saved)
    atomic_file(archive, lambda f: np.savez(f, first_tokens=first_tokens, offsets=offsets,
                   downstream_tokens=followers, native_hard_and_endpoint_raw_and_normalized=packed,
                   columns=("hard_raw","endpoint_raw","hard_normalized","endpoint_normalized")))
    quantities = ("overall","first_stage_return","same_followup_state_return","changed_branch_weight","stage1","stage2")
    deltas = np.asarray(parts) * 100
    diagnosis = {k: intervals(deltas[:, i], np.asarray(logs)) for i,k in enumerate(quantities)}
    return {"native_original_mapping_sha": digest(HARD_MAPPING), "exact_official_frames": 450, "native_followup_requests": len(followers),
            "all_normalized_weights_bitwise_equal": changed == 0, "first_frames_with_normalized_weight_change": changed,
            "raw_weights_bitwise_equal": np.array_equal(packed[:, 0].view(np.uint64),packed[:, 1].view(np.uint64)),
            "max_abs_normalized_weight_difference": max_weight, "all_group_rows": bind(archive), "paired_34_recordings": diagnosis}


def report():
    c = prepare()
    r = {}
    official = {}
    logs, tokens = array("TEST", "session").astype(str), array("TEST", "token").astype(str)
    rates = {}
    for key in ("v1","v2","navhard"):
        split = "NAVHARD" if key == "navhard" else "TEST"
        own = bind(HOME / split / key / "complete.json")
        forecast = read(HOME / split / "forecast.json")["actual"]
        if key != "navhard":
            validated_score(TASK / own["path"], NAME, forecast["sha256"], key)
        for n, proof in ((FIXED, c["controls"][FIXED][key]), (SOFT, c["controls"][SOFT][key]), (NAME, own)):
            native, result, rows, artifacts = verify_per_scene(proof, n, key)
            out = {field: result[field] for field in ("value","stage1","stage2") if field in result}
            r.setdefault(n,{})[key] = {**out, "native": proof, "actual_commands": native["predictions"][n], "per_request": artifacts}
            if key=="navhard":
                # Use round-trip decimal parsing to rule out pandas normalization artifacts.
                p = TASK/artifacts["path"]
                official[n] = pd.read_csv(p,dtype={"token":str},float_precision="round_trip").set_index("token")
            else:
                rates.setdefault(key,{})[n] = rows.loc[tokens,"score"].to_numpy() * 100
    comparison = {m: {base: intervals(scores[NAME]-scores[base], logs) for base in (FIXED,SOFT)} for m,scores in rates.items()}
    mechanism = branches(official)
    if not np.isclose(mechanism["paired_34_recordings"]["overall"]["value"],r[NAME]["navhard"]["value"]-r[FIXED]["navhard"]["value"],atol=1e-8):
        raise ValueError("The branch comparison did not reproduce the native full group totals")
    unchanged(HOME / "accepted.json", {"registered": bind(LOCK), "single_treatment": NAME,
              "fully_observed_native_metrics": r, "paired_NAVTEST_44_recordings": comparison,
              "official_linked_B_hard_vs_endpoint": mechanism, "source_native": {role:bind(HOME/"source"/role/"accepted.json") for role in ("B","C")},
              "B_native_dual_eligible": r[NAME]["v2"]["value"]>=92 and r[NAME]["navhard"]["value"]>=45,
              "A_unchanged": True, "extra_HUG_only_after_preceding_native_HUG_opportunities": True})
    print({rule:tuple(row[key]["value"] for key in ("v1","v2","navhard")) for rule,row in r.items()},mechanism["all_normalized_weights_bitwise_equal"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("smoke","offline","online","source","score","report"))
    parser.add_argument("--split",choices=tuple(EXPECTED))
    parser.add_argument("--role",choices=("B","C"))
    parser.add_argument("--protocol",choices=("v1","v2","navhard"))
    a=parser.parse_args()
    if a.action in ("smoke","report"):
        {"smoke":smoke,"report":report}[a.action]()
    elif a.action in ("offline","online"):
        {"offline":offline,"online":online}[a.action](a.split)
    elif a.action=="source":
        source(a.role)
    else:
        score(a.protocol)
