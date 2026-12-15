"""Audit all finite initial commands and certify equal local/native transition contracts."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from credit_inertia import FEATURES, TASK, identity, publish, read
from credit_inertia_agentinput_export import load_arrays, pack
from credit_inertia_formal_data import frame_window, population
from tracking_geometry import activate_runtime
from world4scorer_public import EVIDENCE, ROOT
from world4scorer_public_control import POLICIES, Rollout, TRACKED_SECONDS, risk


WIDTH = 64
POSE_TOL = 1e-6
BASELINE = np.arange(WIDTH, dtype=np.int16)


def canonical_delta(a, b):
    difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
    angle = a[..., 2].astype(np.float64) - b[..., 2].astype(np.float64)
    difference[..., 2] = np.abs(np.arctan2(np.sin(angle), np.cos(angle)))
    return difference


def ec_matrix(rollout, previous, current, steps):
    """Evaluate every previous/current proposal with the author threshold and overlap."""
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as metric

    old, new = previous[:, steps:], current[:, :-steps]
    ticks = np.arange(len(new[0])) * TRACKED_SECONDS
    prev = metric.extract_features(old, ticks)
    next_ = metric.extract_features(new, ticks)
    ec = np.ones((WIDTH, WIDTH), dtype=bool)
    for field in FEATURES:
        distance = next_[field][None, :, :] - prev[field][:, None, :]
        rms = metric.calculate_rms(distance.reshape(-1, distance.shape[-1]))
        ec &= (rms <= getattr(metric, f"{field}_threshold")).reshape(WIDTH, WIDTH)
    return ec


def transition(bases, allowed):
    return risk(bases[None], allowed).argmax(axis=1).astype(np.int16)


def propagate(mapper, candidates, starts):
    slots, trajectories = [], []
    indices = starts
    for stage in range(len(mapper)):
        indices = mapper[stage][indices]
        plans = candidates[stage + 1][indices]
        slots.append(len(np.unique(indices)))
        trajectories.append(bool((canonical_delta(plans, plans[:1]) <= POSE_TOL).all()))
    return np.array(slots, dtype=np.int16), np.array(trajectories, dtype=bool)


def verify_seed(poses, native_poses, choices, online, step, chosen, *, until_target=False):
    point, slot, physical = int(chosen), [], []
    for i in range(step, len(choices)):
        point = int(choices[i][point])
        equal_command = (canonical_delta(poses[i + 1, point], native_poses[i + 1, online[i + 1]]) <= POSE_TOL).all()
        slot.append(point == online[i + 1])
        physical.append(equal_command)
    return (slot[-1], physical[-1], point) if until_target else (slot, physical, point)


def initialize():
    global ROLLOUT
    ROLLOUT = Rollout()


def audit_group(indices):
    import pandas as pd
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    from score import load_cache, verify_cache_identity

    native_sims, clocks, meta = {}, {}, []
    for i in indices:
        token = ARRAYS["token"][i]
        log, path = CACHE_PATHS[token]
        cache = load_cache(path)
        verify_cache_identity(cache, "v2.2", log, token)
        clocks[i] = float(cache.timepoint.time_s)
        meta.append((str(token), cache.log_name, clocks[i], cache.scene_type))
        native_sims[i] = ROLLOUT.commands(cache.ego_state, ARRAYS["proposals"][i, 3], cache.trajectory)
    earlier = infer_start_adjacent_mapping(pd.DataFrame(meta, columns=("token", "log_name", "start_time", "frame_type")))
    known = {ARRAYS["token"][i]: i for i in indices}
    result = []
    native_edges = {}
    mismatched_native_choice = 0
    for i in indices:
        token = ARRAYS["token"][i]
        if not ARRAYS["available"][i].all():
            result.append((i, 1, None))
            continue
        chain = [token]
        for _ in range(3):
            previous = earlier.get(chain[-1])
            if previous is None:
                break
            chain.append(previous)
        if len(chain) < 4:
            result.append((i, 2, None))
            continue
        chain.reverse()
        _, frames = frame_window(ROWS[i])
        if chain != [row["token"] for row in frames]:
            result.append((i, 3, None))
            continue
        sequence = [known[t] for t in chain]
        local = ARRAYS["local"][i]
        menu = ARRAYS["proposals"][i]
        score = ARRAYS["base"][i]
        base_choices = ARRAYS["chosen"][i]
        official_menu = ARRAYS["proposals"][sequence, 3]
        official_score = ARRAYS["base"][sequence, 3]
        online = ROUTING["action_id"][sequence, POLICIES.index("online")]
        trajectories_exact = (menu == official_menu).all(axis=(1, 2, 3))
        emissions_exact = (score == official_score).all(axis=1)
        error = canonical_delta(menu, official_menu)
        positions_max = error[..., :2].max(axis=(1, 2, 3))
        headings_max = error[..., 2].max(axis=(1, 2))
        base_max = np.abs(score.astype(np.float64) - official_score).max(axis=1)
        local_sims = ROLLOUT.local(local, ARRAYS["available"][i], menu)
        steps, ec_diff, local_map, native_map, checks = [], [], [], [], []
        for slot, (prev, curr) in enumerate(zip(sequence[:-1], sequence[1:], strict=True)):
            delta = round((clocks[curr] - clocks[prev]) / TRACKED_SECONDS)
            local_compat = ec_matrix(ROLLOUT, local_sims[slot], local_sims[slot + 1], 5)
            key = prev, curr, delta
            if key not in native_edges:
                native_edges[key] = ec_matrix(ROLLOUT, native_sims[prev], native_sims[curr], delta)
            global_compat = native_edges[key]
            steps.append(delta)
            ec_diff.append(int(np.count_nonzero(local_compat != global_compat)))
            local_map.append(transition(score[slot + 1], local_compat))
            native_map.append(transition(official_score[slot + 1], global_compat))
            if native_map[-1][online[slot]] != online[slot + 1]:
                mismatched_native_choice += 1
            if i < 8:
                for candidate in (0, 17, 43, 63):
                    direct = ROLLOUT.comparison(local_sims[slot][candidate], local_sims[slot + 1], 5)
                    np.testing.assert_array_equal(direct, local_compat[candidate])
                    direct = ROLLOUT.comparison(native_sims[prev][candidate], native_sims[curr], delta)
                    np.testing.assert_array_equal(direct, global_compat[candidate])
                    checks.append(2 * WIDTH)
        local_map, native_map = np.stack(local_map), np.stack(native_map)
        local_counts, local_cmds = propagate(local_map, menu, BASELINE)
        native_counts, native_cmds = propagate(native_map, official_menu, BASELINE)
        slot_agree, physical_agree, _ = verify_seed(menu, official_menu, local_map, online, 0, base_choices[0])
        suffix_counts, suffix_cmd, suffix_match, suffix_slot = [], [], [], []
        for depth in (1, 2, 3):
            start = 3 - depth
            unique, same = propagate(local_map[start:], menu[start:], BASELINE)
            slot_match, pose_match, chosen = verify_seed(menu, official_menu, local_map, online, start,
                                                         base_choices[start], until_target=True)
            if chosen != ROUTING["action_id"][i, POLICIES.index(f"window-{depth}")]:
                raise ValueError("Diagnostic replay differs from the frozen strict arm")
            suffix_counts.append(unique[-1])
            suffix_cmd.append(same[-1])
            suffix_match.append(pose_match)
            suffix_slot.append(slot_match)
        result.append((i, 0, {"trajectory_exact_by_slot": trajectories_exact, "base_exact_by_slot": emissions_exact,
                 "pos_max_by_slot": positions_max, "yaw_max_by_slot": headings_max, "base_max_by_slot": base_max,
                 "steps": steps, "ec_mismatch": ec_diff, "local_F": local_map, "native_F": native_map,
                 "local_earliest_num_distinct_slots": local_counts, "local_earliest_physical_sync": local_cmds,
                 "native_earliest_num_distinct_slots": native_counts, "native_earliest_physical_sync": native_cmds,
                 "earliest_seed_matches_online_slot": slot_agree, "earliest_seed_matches_online_physical": physical_agree,
                 "suffix_num_distinct_slots": suffix_counts, "suffix_physical_sync": suffix_cmd,
                 "suffix_seed_matches_online_physical": suffix_match, "suffix_seed_matches_online_slot": suffix_slot,
                 "official_bool_checks": sum(checks)}))
    if mismatched_native_choice:
        raise ValueError(f"The independent native replay differed from {mismatched_native_choice} original online decisions")
    return result


def summarize(scope, data, counts, assignment, source, routing, evidence):
    certified = (data["trajectory_exact_by_slot"].all(axis=1) & data["base_exact_by_slot"].all(axis=1) &
                 (data["steps"] == 5).all(axis=1) & (data["ec_mismatch"] == 0).all(axis=1))
    data["certified_transition"] = certified
    function_equal = (data["local_F"] == data["native_F"]).all(axis=(1, 2))
    if not function_equal[certified].all():
        raise ValueError("An equal transition contract generated a different finite function")
    if not data["earliest_seed_matches_online_slot"][certified[:, None] & (data["local_earliest_num_distinct_slots"] == 1)].all():
        raise ValueError("Certain finite-state convergence failed against the independent online plan")
    receipt = ROOT / scope / "mechanism"
    receipt.mkdir(exist_ok=True)
    file = receipt / "audited-chains.npz"
    pack(file, **data)
    frame = receipt / "population.npz"
    pack(frame, token=ARRAYS["token"], status=assignment)

    def proportions(mask):
        if not mask.any():
            return {"rows": 0}
        values = {key: data[key][mask].mean(axis=0).tolist() for key in (
            "local_earliest_physical_sync", "native_earliest_physical_sync", "earliest_seed_matches_online_slot",
            "earliest_seed_matches_online_physical", "suffix_physical_sync",
            "suffix_seed_matches_online_physical", "suffix_seed_matches_online_slot")}
        setting = {name: (data[key][mask] == 1).mean(axis=0).tolist() for name, key in (
            ("initial_slots_sync", "local_earliest_num_distinct_slots"),
            ("native_initial_slots_sync", "native_earliest_num_distinct_slots"),
            ("suffix_slots_sync", "suffix_num_distinct_slots"))}
        return {"rows": int(mask.sum()), **values, **setting}

    doc = {"status": "PASS", "scope": scope, "rows": len(assignment), "request_source_sha256": identity(source),
           "official_five_arm_routing_sha256": identity(routing), "audit_sha256": identity(file),
           "population_sha256": identity(frame), "eligible_four_slot_same_online_chains": int(counts[0]),
           "missing_four_view_slot": int(counts[1]), "no_three_edge_original_chain": int(counts[2]),
           "chain_uses_different_observed_tick": int(counts[3]),
           "same_menus_by_slot": data["trajectory_exact_by_slot"].sum(axis=0).tolist(),
           "same_base_scores_by_slot": data["base_exact_by_slot"].sum(axis=0).tolist(),
           "max_pos_error_by_slot_m": data["pos_max_by_slot"].max(axis=0).tolist(),
           "max_yaw_error_by_slot_rad": data["yaw_max_by_slot"].max(axis=0).tolist(),
           "max_base_score_error_by_slot": data["base_max_by_slot"].max(axis=0).tolist(),
           "total_ec_mismatches": int(data["ec_mismatch"].sum()),
           "chains_with_ec_diff": int((data["ec_mismatch"] != 0).any(axis=1).sum()),
           "chains_with_nonfive_native_step": int((data["steps"] != 5).any(axis=1).sum()),
           "function_exact_chains": int(function_equal.sum()), "certified_chains": int(certified.sum()),
           "official_bool_checks": int(data["official_bool_checks"].sum()), "pose_equivalence_atol_m_or_rad": POSE_TOL,
           "rates_on_all_matching_online_chains": proportions(np.ones(len(certified), dtype=bool)),
           "rates_on_exact_contract_chains": proportions(certified)}
    publish(evidence, doc)
    publish(receipt / "PASS.json", {"status": "PASS", "rows": len(assignment), "scope": scope,
                                   "certified_chains": int(certified.sum()), "report_sha256": identity(evidence)})
    print(f"World4Scorer {scope}: {int(certified.sum())}/{counts[0]} eligible chains have exact local/online contracts", flush=True)


def run(scope, workers):
    global ARRAYS, ROUTING, ROWS, CACHE_PATHS
    activate_runtime("v2.2", ROOT / "mechanism-runtime")
    sys.path.insert(0, str(TASK / "src/native"))
    from score import population as official

    folder = ROOT / scope
    source = folder / "requests.npz"
    routing = folder / "predictions/routing.npz"
    proof = read(folder / "predictions/PASS.json")
    if (proof["status"], proof["source_sha256"], proof["routing_sha256"]) != (
            "PASS", identity(source), identity(routing)):
        raise ValueError("Mechanism audit must use the exact frozen five-arm predictions")
    ARRAYS, ROUTING = load_arrays(source), load_arrays(routing)
    np.testing.assert_array_equal(ARRAYS["token"], ROUTING["token"])
    metadata = {r["token"]: r for r in population("TEST")}
    ROWS = [metadata[token] for token in ARRAYS["token"]]
    CACHE_PATHS, _, _ = official("TEST", "v2.2")
    jobs = defaultdict(list)
    for i, row in enumerate(ROWS):
        jobs[CACHE_PATHS[row["token"]][0]].append(i)
    if workers == 1:
        initialize()
        output = list(map(audit_group, jobs.values()))
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs), workers), initializer=initialize,
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            output = list(pool.map(audit_group, jobs.values()))
    ordered = sorted((item for part in output for item in part), key=lambda item: item[0])
    if [row[0] for row in ordered] != list(range(len(ROWS))):
        raise ValueError("Incomplete mechanism population")
    assignment = np.array([row[1] for row in ordered], dtype=np.int8)
    counts = np.bincount(assignment, minlength=4)
    selected = [row[2] for row in ordered if row[1] == 0]
    if not selected:
        raise ValueError("No complete online chain matched the observed history")
    verdicts = {key: np.stack([rec[key] for rec in selected]) for key in selected[0]}
    verdicts["token"] = ARRAYS["token"][assignment == 0]
    verdicts["session"] = np.asarray([row["session"] for i, row in enumerate(ROWS) if assignment[i] == 0])
    summarize(scope, verdicts, counts, assignment, source, routing, EVIDENCE / f"mechanism-{scope}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("fixture", "gate", "full"), required=True)
    p.add_argument("--workers", type=int, default=28)
    args = p.parse_args()
    if not 1 <= args.workers <= 48:
        p.error("Use at most 48 allocated CPU workers")
    run(args.scope, args.workers)
