"""Register, extract, certify and independently audit the frozen natural-risk target board."""

import argparse
from collections import Counter
import lzma
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter, sleep

import numpy as np

from build_candidate_bank import write_npz
from natural_actor_transfer_sat import GRIDS, GAP_RANGE, LENGTH_RANGE, WIDTH_RANGE, TIMES, solve
from qwen_cohort import PILOT, digest, read, write_local
from world_view_inputs import require


IN = PILOT / "results/natural-risk-panel"
INPUT = IN / "inputs.json"
OUT = PILOT / "results/natural-actor-transfer"
PROTO = OUT / "protocol.json"
NAMES = ("original_p", "mild_slowdown", "strong_slowdown", "mild_speedup", "native_seed1", "native_seed2",
         "native_seed3", "probe_coast", "probe_plus1", "probe_minus1p5", "probe_minus3")
OFFICIAL_ROOT = PILOT.parent.parent / "ReCogDrive/1015-query_fp32_baseline"
SCORE_SRC = PILOT.parent.parent / "Alpamayo/1121-first-baselines/code/navsim"
PDM = OFFICIAL_ROOT / "runtime/navsim/planning/simulation/planner/pdm_planner"
BASIC = {"token", "paths41", "ego_vehicle_lwo", "probe_contact", "a_relative_xy", "a_yaw", "a_position_error",
         "a_yaw_error", "b_relative_xy", "b_yaw", "b_presence"}


def freeze(path, payload):
    if path.exists():
        require(read(path) == payload, f"Frozen artifact changed: {path}")
    else:
        write_local(path, payload)


def bind(paths):
    return {str(p): digest(p) for p in paths}


def roster():
    cases = read(INPUT)["cases"]
    require(len(cases) == len({x["session"] for x in cases}) == len({x["query"]["token"] for x in cases}) == 96
            and Counter(c["risk_class"] for c in cases) == {"closing_lead": 48, "crossing_cut_in": 48},
            "Input must be the frozen 96 unique drives, split evenly across the two risk groups")
    require(all(c["query"]["splits"] == ["TRAIN"] for c in cases), "Target board is not TRAIN-only")
    return cases


def register():
    cases = read(INPUT)["cases"]
    require(len(cases) == len({c["session"] for c in cases}) == 96
            and sorted(Counter(c["risk_class"] for c in cases).values()) == [48, 48], "Board membership differs")
    source = [SCORE_SRC / "score.py", OFFICIAL_ROOT / "inputs/binding.json",
              OFFICIAL_ROOT / "runtime/navsim/evaluate/pdm_score.py", PDM / "simulation/pdm_simulator.py",
              PDM / "scoring/pdm_scorer.py", PDM / "utils/pdm_array_representation.py",
              PDM / "observation/pdm_observation.py",
              OFFICIAL_ROOT / "runtime/navsim/planning/metric_caching/metric_cache_processor.py"]
    freeze(PROTO, {"schema": 1, "input_sha256": digest(INPUT), "group_counts": dict(Counter(x["risk_class"] for x in cases)),
                   "frozen_actions": list(NAMES), "probe_actions": list(NAMES[7:]), "target_actions": list(NAMES[:7]),
                   "official_source_sha256": bind(source), "time_s": TIMES.tolist(), "target_mapping": "Exact frozen track token at tick 0",
                   "contact": "Any Shapely intersects (boundary included) at official 41 ticks while target exists",
                   "bounds": {"gap": list(GAP_RANGE), "length": list(LENGTH_RANGE), "width": list(WIDTH_RANGE)},
                   "grid_steps": {k: list(v) for k, v in GRIDS.items()}, "primary": "fine",
                   "teacher_a": {"axis_past_velocity_preferred_m_s": .75, "velocity_radius_floor_m_s": .5,
                                 "yaw_radius_at_four_s_rad": float(np.pi / 6), "presence": "all 41 ticks assumed"},
                   "teacher_b": {"target_future_inputs": ["displacement relative to its own initial center", "yaw", "presence"],
                                 "retained_private": ["absolute along-line phase", "target length", "target width", "seven target contact labels"]},
                   "evaluation_stages": ["register", "collect and seal", "blind lock", "independent Shapely label release", "official full-scene comparison"]})


def check_protocol():
    att = read(PROTO)
    require(att["input_sha256"] == digest(INPUT) and att["frozen_actions"] == list(NAMES), "Freeze changed")
    require(all(digest(Path(path)) == sha for path, sha in att["official_source_sha256"].items()), "Official runtime source changed")


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def wrap(yaw):
    return np.arctan2(np.sin(yaw), np.cos(yaw))


def unit(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


class Official:
    def __init__(self):
        sys.path.insert(0, str(SCORE_SRC))
        from score import runtime, scoring

        runtime(1)
        os.environ["NAVSIM_EXP_ROOT"] = str(OUT / "runtime")
        if np.__version__.startswith("1."):
            sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
        self.sampling, self.simulator, self.scorer, _ = scoring(1)
        require(self.sampling.num_poses == 40 and self.sampling.interval_length == .1, "Unexpected official clock")
        self.car = self.scorer._vehicle_parameters
        self.lwo = np.array([self.car.length, self.car.width, self.car.rear_axle_to_center])

    def load(self, case):
        path = Path(case["scoring"]["cache_v1"])
        require(path.name == "metric_cache.pkl" and path.parent.name == case["query"]["token"], "Cache token path mismatch")
        with lzma.open(path, "rb") as stream:
            return pickle.load(stream)

    def execute(self, plans, cache):
        from navsim.common.dataclasses import Trajectory
        from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

        initial = cache.ego_state
        vehicle = initial.car_footprint.vehicle_parameters
        require(np.allclose([vehicle.length, vehicle.width, vehicle.rear_axle_to_center], self.lwo, atol=1e-10),
                "Scorer and official cache use different footprints")
        native_sampling = TrajectorySampling(num_poses=8, interval_length=.5)
        reference = get_trajectory_as_array(cache.trajectory, self.sampling, initial.time_point)
        actual = []
        for p in plans:
            converted = transform_trajectory(Trajectory(p, native_sampling), initial)
            expected = get_trajectory_as_array(converted, self.sampling, initial.time_point)
            # Each independent official score uses [reference, candidate]. Keep exactly that shape.
            state = self.simulator.simulate_proposals(np.stack((reference, expected)), initial)[1]
            actual.append(state)
        states = np.stack(actual)
        require(states.shape[:2] == (11, 41) and np.isfinite(states).all(), "Official pose clock or horizon changed")
        require(np.allclose(states[:, 0, :3], initial.rear_axle.serialize(), atol=1e-9), "Execution start differs by candidate")
        coords = state_array_to_coords_array(states, self.car)
        return states, coords


def target_geometry(case, cache):
    token = case["screening_target"]["track_token"]
    obs = cache.observation
    require(obs._observation_sample_res == 1 and obs._sample_interval == .1
            and list(obs._global_to_local_idcs[:41]) == list(range(41)), "Cache is not direct 10 Hz replay")
    presence = np.array([token in obs[j].token_to_idx for j in range(41)], dtype=bool)
    if not presence[0]:
        return None, {"reason": "no_exact_target_current_track", "target_track_token": token,
                      "target_seen_ticks": np.flatnonzero(presence).tolist(), "in_unique_objects": token in obs.unique_objects,
                      "current_token_count": len(obs[0].tokens), "current_prefix_candidates": [t for t in obs[0].tokens if str(t).startswith(token[:8])]}
    vertices = np.full((41, 4, 2), np.nan)
    for i in np.flatnonzero(presence):
        polygon = obs[i][token]
        require(obs[i].tokens.count(token) == 1 and polygon.is_valid and polygon.geom_type == "Polygon",
                "Ambiguous or invalid cached target geometry")
        points = np.asarray(polygon.exterior.coords)[:4]
        require(len(polygon.exterior.coords) == 5 and points.shape == (4, 2), "Target polygon is not cached rectangle")
        vertices[i] = points
    fwd = vertices[:, 0] - vertices[:, 1]  # nuPlan OrientedBox FL, RL, RR, FR
    side = vertices[:, 1] - vertices[:, 2]
    center = vertices.mean(axis=1)
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0])
    length = np.linalg.norm(fwd[presence], axis=1)
    width = np.linalg.norm(side[presence], axis=1)
    dims = np.array([length[0], width[0]])
    obj = obs.unique_objects[token]
    require(obj.track_token == token and np.allclose(dims, [obj.box.length, obj.box.width], atol=1e-7)
            and np.max(abs(length - dims[0])) < 1e-7 and np.max(abs(width - dims[1])) < 1e-7
            and abs(float(wrap(yaw[0] - obj.center.heading))) < 1e-7,
            "Cache rectangle order or target dimensions changed")
    initial = np.asarray(cache.ego_state.rear_axle.serialize())
    current_local = (center[0] - initial[:2]) @ rotation(initial[2])
    observed = np.asarray(case["screening_target"]["current_box_xy_lw_yaw"])
    delta = np.linalg.norm(current_local - observed[:2])
    yaw_err = float(abs(wrap(yaw[0] - initial[2] - observed[4])))
    if delta > .35 or yaw_err > .20:
        return None, {"reason": "track_current_annotation_pose_mismatch", "target_track_token": token,
                      "center_error_m": float(delta), "heading_error_rad": yaw_err}
    info = {"target_track_token": token, "center_error_m": float(delta), "heading_error_rad": yaw_err,
            "observed_ticks": int(presence.sum()), "last_present_tick": int(np.flatnonzero(presence)[-1]),
            "one_raw_sample_constant_fallback_possible": bool(np.max(np.linalg.norm(center[presence] - center[0], axis=1)) < 1e-9),
            "object_class": str(obj.tracked_object_type), "cache_object_mapping": "track_token and current geometry checked"}
    return (vertices, center, yaw, presence, dims, initial), info


def public_private(case, official, states, coords, target):
    vertices, center, yaw, presence, dims, initial = target
    token = case["query"]["token"]
    screened = case["screening_target"]
    vel = np.asarray(screened["fitted_velocity_mps"])
    axis_local_yaw = float(np.arctan2(*vel[::-1])) if np.linalg.norm(vel) >= .75 else screened["current_box_xy_lw_yaw"][4]
    axis_world_yaw = initial[2] + axis_local_yaw
    q = rotation(axis_world_yaw)
    actor_in_axis = (center[0] - initial[:2]) @ q
    offset = np.array([0., actor_in_axis[1]])
    # Current actor phase is actor_in_axis[0]. No along-line absolute center reaches a blind file.
    relative_paths = np.concatenate(((states[..., :2] - initial[:2]) @ q - offset,
                                     wrap(states[..., 2] - axis_world_yaw)[..., None]), axis=-1)
    relative_xy = np.zeros((41, 2))
    relative_xy[presence] = (center[presence] - center[0]) @ q
    yaw_script = np.zeros(41)
    yaw_script[presence] = wrap(yaw[presence] - axis_world_yaw)
    speed = vel @ rotation(axis_local_yaw)
    by_annotation = screened["current_box_xy_lw_yaw"][4]
    public = dict(token=np.array(token), paths41=relative_paths, ego_vehicle_lwo=official.lwo,
                  a_relative_xy=TIMES[:, None] * speed, a_yaw=np.full(41, float(wrap(by_annotation-axis_local_yaw))),
                  a_position_error=TIMES * max(.5, screened["fit_residual_rms_m"]), a_yaw_error=TIMES * (np.pi / 24),
                  b_relative_xy=relative_xy, b_yaw=yaw_script, b_presence=presence)
    private = dict(token=np.array(token), ego_states_world=states, ego_coords_world=coords,
                   actor_corners_world=vertices, present=presence, target_dimensions_lw=dims,
                   target_phase_m=np.array(actor_in_axis[0]), target_center_world=center, target_yaw_world=yaw,
                   actor_axis_world=np.asarray([*initial[:2], axis_world_yaw]), lateral_offset_m=np.array(offset[1]))
    require(np.array_equal(public["b_relative_xy"][0], np.zeros(2)) and np.count_nonzero(public["a_relative_xy"][0]) == 0,
            "An absolute target position escaped into a blinded template")
    return public, private


def contact_labels(ego_coords, actor_vertices, presence):
    from shapely import intersects
    from shapely.creation import polygons
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import coords_array_to_polygon_array

    start = perf_counter()
    ego = coords_array_to_polygon_array(ego_coords)
    actor = polygons(actor_vertices[presence])
    frame = np.zeros(ego.shape, dtype=bool)
    frame[:, presence] = intersects(ego[:, presence], actor[None])
    hit = frame.any(axis=1)
    first = np.where(hit, frame.argmax(axis=1), -1)
    return hit, first, perf_counter() - start


def pick_actions(case):
    token = case["query"]["token"]
    p = IN / "choices" / f"{token}.json"
    if not p.is_file():
        return None
    receipt = read(p)
    actions = receipt["actions"]
    require(receipt["manifest_sha256"] == digest(INPUT) and receipt["token"] == token
            and receipt["session"] == case["session"] and tuple(row["candidate_name"] for row in actions) == NAMES
            and tuple(row["candidate_index"] for row in actions) == tuple(range(11)), "Frozen candidate identity or order changed")
    plans = []
    for row in actions:
        raw = np.asarray(row["native_trajectory"], dtype=np.float64)
        proposed = np.asarray(row["submitted_trajectory"], dtype=np.float64)
        require(raw.shape == (50, 3) and proposed.shape == (8, 3) and np.array_equal(raw[4:40:5], proposed)
                and np.isfinite(proposed).all(), "Invalid official candidate plan")
        plans.append(proposed)
    return p, np.asarray(plans)


def collect_case(case, official, cache_only):
    token = case["query"]["token"]
    pc = OUT / "cache-audit" / (token + ".json")
    rc = OUT / "receipts" / (token + ".json")
    if cache_only and pc.exists():
        return True
    if not cache_only and rc.exists():
        return True
    action_source = None if cache_only else pick_actions(case)
    if not cache_only and action_source is None:
        return False
    start = perf_counter()
    cache = official.load(case)
    decoded = perf_counter()
    target, info = target_geometry(case, cache)
    examined = perf_counter()
    base = {"token": token, "session": case["session"], "risk_class": case["risk_class"], **info,
            "cache_path": case["scoring"]["cache_v1"], "ego_vehicle_length_width_rear_axle_to_center": official.lwo.tolist(),
            "cache_decode_s": decoded - start, "exact_target_extract_s": examined - decoded,
            "target_mapping_valid": target is not None}
    if not pc.exists():
        write_local(pc, base)
    if cache_only:
        return True
    source, plans = action_source
    if target is None:
        write_local(rc, {**base, "choices_sha256": digest(source), "status": "unavailable"})
        return True
    states, coords = official.execute(plans, cache)
    executed = perf_counter()
    public, private = public_private(case, official, states, coords, target)
    probe, _, probe_s = contact_labels(coords[7:], target[0], target[3])
    public["probe_contact"] = probe
    require(set(public) == BASIC, "Blind bundle schema changed")
    bsha = write_npz(OUT / "blind" / (token + ".npz"), **public)
    osha = write_npz(OUT / "sealed-geometry" / (token + ".npz"), **private)
    write_local(rc, {**base, "status": "sealed", "choices_sha256": digest(source), "blind_input_sha256": bsha,
                     "sealed_geometry_sha256": osha, "official_ego_replay_s": executed - examined, "four_probe_geometry_s": probe_s})
    return True


def statuses(cases, subfolder):
    return [read(p) for c in cases if (p := OUT / subfolder / (c["query"]["token"] + ".json")).exists()]


def collect(cases, cache_only=False, follow=False):
    runner = Official()
    done = set()
    while True:
        for c in cases:
            token = c["query"]["token"]
            if token not in done and collect_case(c, runner, cache_only):
                done.add(token)
                if len(done) % 8 == 0:
                    print(f"{'cache' if cache_only else 'collect'} {len(done)}/{len(cases)}", flush=True)
        if not follow or len(done) == len(cases):
            break
        sleep(8)
    rows = statuses(cases, "cache-audit" if cache_only else "receipts")
    write_local(OUT / ("cache-mapping.json" if cache_only else "collection.json"), {
        "done": len(rows), "mapping_valid": sum(r["target_mapping_valid"] for r in rows), "expected": len(cases),
        "mapping_failures": [r for r in rows if not r["target_mapping_valid"]], "rows": rows})
    print(f"{'cache' if cache_only else 'collect'} {len(done)}/{len(cases)}", flush=True)


def choice_lock():
    path = IN / "choices-lock.json"
    lock = read(path)
    require(lock["manifest_sha256"] == digest(INPUT) and lock["cases"] == 96, "Native choices lock uses different input")
    require(set(lock["choices_sha256"]) == {c["query"]["token"] for c in roster()}, "Native choices lock is incomplete")
    for token, sha in lock["choices_sha256"].items():
        require(digest(IN / "choices" / (token + ".json")) == sha, "A native per-case receipt changed after freeze")
    return digest(path), lock


def locked_collection(cases):
    choice_sha, official = choice_lock()
    rows = statuses(cases, "receipts")
    require(len(rows) == len(cases) and all(official["choices_sha256"][r["token"]] == r["choices_sha256"] for r in rows),
            "Trajectories are incomplete or differ from official native candidates")
    return choice_sha, rows


def blind_input(entry):
    p = OUT / "blind" / (entry["token"] + ".npz")
    require(digest(p) == entry["blind_input_sha256"], "Blind input changed before certificate")
    with np.load(p, allow_pickle=False) as f:
        require(set(f.files) == BASIC and f["token"].item() == entry["token"], "Blind schema or scene mismatch")
        data = {name: f[name] for name in f.files}
    return data


def certify_one(entry):
    token = entry["token"]
    saved = OUT / "certificates" / (token + ".json")
    if saved.exists():
        old = read(saved)
        require(old["blind_input_sha256"] == entry["blind_input_sha256"] and old["protocol_sha256"] == digest(PROTO),
                "Existing certificate not for frozen inputs")
        return old
    b = blind_input(entry)
    variants = {
        "A": (b["a_relative_xy"], b["a_yaw"], np.ones(41, dtype=bool), b["a_position_error"], b["a_yaw_error"]),
        "B": (b["b_relative_xy"], b["b_yaw"], b["b_presence"], np.zeros(41), np.zeros(41)),
    }
    output = {}
    for teacher, (delta, yaw, present, poserr, yawerr) in variants.items():
        for name, steps in GRIDS.items():
            started = perf_counter()
            pred, count, full = solve(b["paths41"], delta, yaw, present, b["probe_contact"], b["ego_vehicle_lwo"], steps, poserr, yawerr)
            output[teacher + "_" + name] = {"certificate": pred.tolist(), "remaining_parameter_cells": count,
                                           "full_parameter_cells": full, "seconds": perf_counter() - started}
    old = {"token": token, "protocol_sha256": digest(PROTO),
           "blind_input_sha256": entry["blind_input_sha256"], "predictions": output}
    write_local(saved, old)
    return old


def certify(cases):
    sha, rows = locked_collection(cases)
    target = OUT / "blind-predictions.json"
    results = []
    for i, entry in enumerate(rows, 1):
        if entry["status"] == "sealed":
            results.append(certify_one(entry))
        if i % 12 == 0:
            print(f"Blind certificates {i}/{len(rows)}", flush=True)
    freeze(target, {"action_order": list(NAMES[:7]), "certificate_values": {"clear": -1, "abstain": 0, "contact": 1}, "rows": results})
    freeze(OUT / "blind-lock.json", {"input_sha256": digest(INPUT), "protocol_sha256": digest(PROTO), "official_choices_lock_sha256": sha,
          "status": "locked_without_seven_target_labels", "cases": len(results), "expected_cases": len(rows),
          "choices_sha256": {r["token"]: r["choices_sha256"] for r in rows}, "blind_input_sha256": {r["token"]: r["blind_input_sha256"] for r in rows if r["status"] == "sealed"},
          "predictions_sha256": digest(target), "code_sha256": bind([Path(__file__), Path(__file__).with_name("natural_actor_transfer_sat.py")])})
    print(f"Blind lock recorded for {len(results)} cases", flush=True)


def release(cases):
    lock = read(OUT / "blind-lock.json")
    choice_sha, roster_rows = locked_collection(cases)
    require(lock["status"] == "locked_without_seven_target_labels" and lock["official_choices_lock_sha256"] == choice_sha
            and lock["predictions_sha256"] == digest(OUT / "blind-predictions.json") and lock["protocol_sha256"] == digest(PROTO),
            "Seven target labels are still sealed until a valid blind lock")
    Official()  # configure the exact upstream polygon helper and Shapely.
    results = []
    for r in roster_rows:
        if r["status"] != "sealed":
            continue
        token = r["token"]
        p = OUT / "sealed-geometry" / (token + ".npz")
        require(digest(p) == r["sealed_geometry_sha256"] and lock["blind_input_sha256"][token] == r["blind_input_sha256"],
                "Private geometry or associated blind inputs changed")
        b = blind_input(r)
        with np.load(p, allow_pickle=False) as a:
            actual, first, s = contact_labels(a["ego_coords_world"], a["actor_corners_world"], a["present"])
            require(np.array_equal(actual[7:], b["probe_contact"]), "Independent target truth disagrees with four probes")
            geom = np.r_[a["target_phase_m"].item(), a["target_dimensions_lw"]]
            in_support = all(lo <= x <= hi for x, (lo, hi) in zip(geom, (GAP_RANGE, LENGTH_RANGE, WIDTH_RANGE), strict=True))
            active = b["b_presence"]
            displacement_error = np.linalg.norm(b["b_relative_xy"] - b["a_relative_xy"], axis=1)
            theta_error = abs(wrap(b["b_yaw"] - b["a_yaw"]))
            a_dynamics_valid = bool(active.all() and np.all(displacement_error[active] <= b["a_position_error"][active] + 1e-7)
                                    and np.all(theta_error[active] <= b["a_yaw_error"][active] + 1e-7))
        results.append({"token": token, "session": r["session"], "risk_class": r["risk_class"], "contact": actual.tolist(),
                        "first_contact_tick": first.tolist(), "direct_truth_geometry_s": s, "official_ego_replay_s": r["official_ego_replay_s"],
                        "decode_s": r["cache_decode_s"], "target_geometry_extract_s": r["exact_target_extract_s"],
                        "probe_geometry_s": r["four_probe_geometry_s"], "actual_phase_length_width": geom.tolist(),
                        "true_geometry_in_declared_support": in_support, "teacher_a_true_dynamics_inside_envelope_all_ticks": a_dynamics_valid,
                        "a_position_error_max_m": float(displacement_error[active].max()), "a_heading_error_max_rad": float(theta_error[active].max()),
                        "target_present_ticks": r["observed_ticks"], "last_present_tick": r["last_present_tick"],
                        "choice_sha256": r["choices_sha256"], "sealed_geometry_sha256": r["sealed_geometry_sha256"]})
    label_path = OUT / "target-truth.json"
    if label_path.exists():
        existing = read(label_path)
        require(existing["blind_lock_sha256"] == digest(OUT / "blind-lock.json") and [r["contact"] for r in existing["rows"]] == [r["contact"] for r in results],
                "Re-evaluation changed earlier released truth")
    else:
        write_local(label_path, {"blind_lock_sha256": digest(OUT / "blind-lock.json"), "action_order": list(NAMES), "rows": results})
    print(f"Released target truth for {len(results)} cases", flush=True)


def confusion(p, y):
    return {"labelled_contact": int((p == 1).sum()), "labelled_clear": int((p == -1).sum()), "abstained": int((p == 0).sum()),
            "candidate_coverage": float((p != 0).mean()) if len(y) else None,
            "true_contact": int(y.sum()), "true_clear": int((~y).sum()),
            "correct_contact": int(((p == 1) & y).sum()), "correct_clear": int(((p == -1) & ~y).sum()),
            "false_alarm_contact_for_clear": int(((p == 1) & ~y).sum()), "missed_contact_called_clear": int(((p == -1) & y).sum()),
            "true_contacts_among_abstentions": int(((p == 0) & y).sum())}


def cost(values):
    a = np.asarray(values)
    return {"median_s": float(np.median(a)), "p90_s": float(np.quantile(a, .9)), "total_s": float(a.sum())} if len(a) else None


def compare_endpoints(records):
    if not records:
        return {"paired_available_cases": 0}
    a, b = (np.asarray(z, dtype=bool) for z in zip(*records, strict=True))
    return {"paired_available_cases": len(a), "target_positive": int(a.sum()), "any_at_fault_penalty": int(b.sum()),
            "both": int((a & b).sum()), "only_target_geometric_contact": int((a & ~b).sum()),
            "only_official_at_fault_penalty": int((~a & b).sum()), "neither": int((~a & ~b).sum()),
            "cases_with_candidate_variation_target": int((a.any(1) & ~a.all(1)).sum()),
            "cases_with_candidate_variation_at_fault": int((b.any(1) & ~b.all(1)).sum())}


def report(cases):
    labels = read(OUT / "target-truth.json")
    lock = read(OUT / "blind-lock.json")
    require(labels["blind_lock_sha256"] == digest(OUT / "blind-lock.json") and lock["predictions_sha256"] == digest(OUT / "blind-predictions.json"),
            "Physical truth does not match the blind prediction lock")
    pred = {r["token"]: r["predictions"] for r in read(OUT / "blind-predictions.json")["rows"]}
    underlying = {r["token"]: r for r in statuses(cases, "receipts")}
    official = {}
    for record in labels["rows"]:
        token = record["token"]
        p = IN / "scores" / (token + ".json")
        if not p.exists():
            continue
        s = read(p)
        require(s["manifest_sha256"] == digest(INPUT) and s["choices_sha256"] == record["choice_sha256"]
                and s["token"] == token and tuple(r["candidate_name"] for r in s["scores"]) == NAMES,
                "Official endpoint provenance differs from the direct geometry")
        official[token] = [r["no_at_fault_collisions"] for r in s["scores"]]
    populations = {}
    for group in ("all", "closing_lead", "crossing_cut_in"):
        eligible = [case for case in cases if group == "all" or case["risk_class"] == group]
        tokens = {c["query"]["token"] for c in eligible}
        src = [r for r in labels["rows"] if r["token"] in tokens]
        y = np.asarray([r["contact"][:7] for r in src], dtype=bool).reshape(-1, 7)
        methods = {}
        for mode in ("A_fine", "B_fine", "A_coarse", "B_coarse"):
            cert = [pred[r["token"]][mode] for r in src]
            p = np.asarray([r["certificate"] for r in cert], dtype=np.int8).reshape(-1, 7)
            methods[mode] = {**confusion(p, y), "cases_with_at_least_one_label": int((p != 0).any(1).sum()),
                             "cases_with_all_seven_labelled": int((p != 0).all(1).sum()),
                             "empty_probe_consistent_support": sum(z["remaining_parameter_cells"] == 0 for z in cert),
                             "computation_cost": cost([z["seconds"] for z in cert])}
            if mode.startswith("B_"):
                in_support = np.asarray([r["true_geometry_in_declared_support"] for r in src], dtype=bool)
                require(not np.any(((p != 0) & ((p > 0) != y))[in_support]),
                        "A B certificate disagrees with independent geometry inside the frozen support")
        by_action = {action: {"positive": int(y[:, i].sum()), "negative": len(y) - int(y[:, i].sum())} for i, action in enumerate(NAMES[:7])}
        pair = [(r["contact"][:7], np.asarray(official[r["token"]][:7]) < 1) for r in src if r["token"] in official]
        populations[group] = {"frozen_cases": len(eligible), "available_exact_track_cases": len(src), "target_slots": y.size,
                              "target_positive": int(y.sum()), "target_negative": int((~y).sum()),
                              "cases_with_any_target_contact": int(y.any(1).sum()), "cases_with_mixed_target_outcomes": int((y.any(1) & ~y.all(1)).sum()),
                              "cases_target_already_in_contact_at_input": sum(min((step for step in r["first_contact_tick"] if step >= 0), default=-1) == 0 for r in src),
                              "cases_present_through_four_seconds": sum(r["target_present_ticks"] == 41 for r in src),
                              "true_phase_and_box_in_declared_support": sum(r["true_geometry_in_declared_support"] for r in src),
                              "teacher_a_actual_motion_inside_declared_envelope": sum(r["teacher_a_true_dynamics_inside_envelope_all_ticks"] for r in src),
                              "teacher": methods, "per_target_action": by_action, "official_endpoint_cross_tab": compare_endpoints(pair),
                              "direct_true_geometry_cost": {key: cost([r[key] for r in src]) for key in
                                  ("decode_s", "target_geometry_extract_s", "official_ego_replay_s", "direct_truth_geometry_s", "probe_geometry_s")},
                              "mapping_failures": [underlying[t] for t in sorted(tokens) if underlying[t]["status"] != "sealed"]}
    write_local(OUT / "summary.json", {"input_sha256": digest(INPUT), "blind_lock_sha256": labels["blind_lock_sha256"],
                "target_truth_sha256": digest(OUT / "target-truth.json"), "official_endpoint_pairs": len(official),
                "official_at_fault_event": "no_at_fault_collisions < 1, including fractional penalties", "summary": populations})
    print({k: (v["available_exact_track_cases"], v["target_positive"], v["teacher"]["A_fine"]["candidate_coverage"],
               v["teacher"]["B_fine"]["candidate_coverage"], v["official_endpoint_cross_tab"]["paired_available_cases"]) for k, v in populations.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "cache", "collect", "blind", "release", "report"))
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if args.stage == "register":
        register()
        return
    check_protocol()
    cases = roster()
    if args.stage == "cache":
        collect(cases, cache_only=True)
    elif args.stage == "collect":
        if not args.follow:
            choice_lock()
        collect(cases, follow=args.follow)
        if args.follow:
            while not (IN / "choices-lock.json").is_file():
                sleep(8)
            locked_collection(cases)
    elif args.stage == "report" and args.follow:
        report(cases)
        while not all((IN / "scores" / (case["query"]["token"] + ".json")).is_file() for case in cases):
            sleep(8)
        report(cases)
    else:
        {"blind": certify, "release": release, "report": report}[args.stage](cases)


if __name__ == "__main__":
    main()
