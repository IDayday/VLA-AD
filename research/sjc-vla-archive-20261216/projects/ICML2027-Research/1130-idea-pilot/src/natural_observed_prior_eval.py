"""Freeze confirmation inputs and historical priors before opening nineteen candidate outcomes."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

import natural_actor_transfer as actor
from natural_actor_transfer_mix import NAMES as MIXED, verify_submission
from natural_actor_transfer_sat import SAFE, HIT, UNKNOWN
from natural_observed_prior import (OUT, CONFIRM, CONFIRM_INPUT, CALIBRATION, PROTOCOL, T, SCALE, FUTURE_SCALE, BINS,
                                    session, check_protocol, bound_confirmation, historical_prior, private_target, residuals)
from natural_observed_prior_sat import run_pair, nominal_history
from build_candidate_bank import write_npz
from qwen_cohort import digest, read, write_local
from world_view_inputs import require


TARGETS = (*actor.NAMES[:7], *MIXED)
PROBES = actor.NAMES[7:]
BLIND_FIELDS = {"token", "paths41", "ego_lwo", "prior_xy_lwyaw", "velocity", "b_relative_xy", "b_relative_yaw", "b_present"}


def sources(roster):
    root = CONFIRM
    one_file = root / "choices-lock.json"
    mix_file = root / "mixed-menu/candidate-lock.json"
    a, m = read(one_file), read(mix_file)
    n = len(roster)
    tokens = {c["query"]["token"] for c in roster}
    require(a["manifest_sha256"] == digest(CONFIRM_INPUT) and a["cases"] == n and set(a["choices_sha256"]) == tokens
            and m["source_manifest_sha256"] == digest(CONFIRM_INPUT) and m["source_choices_sha256"] == digest(one_file)
            and m["cases"] == n and set(m["candidate_receipt_sha256"]) == tokens and m["candidate_names"] == list(MIXED),
            "Candidate receipt hashes do not bind the untouched 64-case roster")
    return {"confirmation_sha256": digest(CONFIRM_INPUT), "drive_lock_sha256": digest(CONFIRM / "drive-lock.json"),
            "choices_lock_sha256": digest(one_file), "mixed_lock_sha256": digest(mix_file)}, a["choices_sha256"], m["candidate_receipt_sha256"]


def candidate_files(token):
    return [CONFIRM / "choices" / f"{token}.json", CONFIRM / "mixed-menu/candidates" / f"{token}.json"]


def replay(plans, cache, engine):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    initial = cache.ego_state
    car = initial.car_footprint.vehicle_parameters
    require(np.array_equal(engine.lwo, [car.length, car.width, car.rear_axle_to_center]), "Ego geometry changed from official carriage")
    sampling = TrajectorySampling(num_poses=8, interval_length=.5)
    reference = get_trajectory_as_array(cache.trajectory, engine.sampling, initial.time_point)
    output = []
    for command in plans:
        expected = get_trajectory_as_array(transform_trajectory(Trajectory(command, sampling), initial), engine.sampling, initial.time_point)
        output.append(engine.simulator.simulate_proposals(np.stack((reference, expected)), initial)[1])
    states = np.stack(output)
    require(states.shape == (len(plans), len(T), 11) and np.isfinite(states).all()
            and np.array_equal(states[:, 0, :3], np.broadcast_to(initial.rear_axle.serialize(), (len(plans), 3))),
            "Official candidate execution state shape or initial anchor changed")
    return states, state_array_to_coords_array(states, engine.car)


def bound_calibration(cal):
    require(cal["protocol_sha256"] == digest(PROTOCOL) and cal["calibration_input_sha256"] == digest(actor.INPUT)
            and all(np.isfinite(cal["radius_multiplier"][m]) and cal["radius_multiplier"][m] > 0 for m in ("A", "B")),
            "A registered development calibration must bind the finite A/B supports")


def seal_one(case, official, expected, mixed):
    token = case["query"]["token"]
    choices, blend = candidate_files(token)
    require(digest(choices) == expected and digest(blend) == mixed, "A locked native candidate source changed")
    path = OUT / "inputs-receipts" / f"{token}.json"
    if path.exists():
        previous = read(path)
        require(previous["choice_input_sha256"] == expected and previous["mixed_input_sha256"] == mixed,
                "Geometry was sealed using another source choice")
        return previous
    raw = read(choices)
    require(raw["token"] == token and raw["manifest_sha256"] == digest(CONFIRM_INPUT)
            and tuple(r["candidate_name"] for r in raw["actions"]) == actor.NAMES, "Native frozen candidate roster differs")
    original = np.asarray([r["submitted_trajectory"] for r in raw["actions"]], dtype=np.float64)
    full_native = np.asarray([r["native_trajectory"] for r in raw["actions"]], dtype=np.float64)
    require(original.shape == (11, 8, 3) and np.array_equal(original, full_native[:, 4:40:5]), "Submitted native paths changed")
    mix = read(blend)
    require(mix["main_choice_source_sha256"] == expected, "Changed original-p and probe ancestry")
    mix_native = verify_submission(token, mix, raw)
    planned_targets = np.concatenate((original[:7], mix_native))
    t0 = perf_counter()
    prior, evidence = historical_prior(case)
    t1 = perf_counter()
    cache = official.load(case)
    t2 = perf_counter()
    actual, audit = actor.target_geometry(case, cache)
    t3 = perf_counter()
    info = {"token": token, "session": session(case), "risk_class": case["risk_class"],
            "choice_input_sha256": expected, "mixed_input_sha256": mixed, "history_slots": evidence,
            "past_available": prior is not None, "target_mapping_available": actual is not None,
            "target_mapping_audit": audit, "history_load_s": t1-t0, "official_cache_load_s": t2-t1,
            "target_geometry_extract_s": t3-t2}
    if actual is None:
        info["status"] = "missing_exact_target"
        write_local(path, info)
        return info
    current = np.asarray(cache.ego_state.rear_axle.serialize())
    tx, cs = replay(planned_targets, cache, official)
    t4 = perf_counter()
    require(cs.shape == (19, 41, 5, 2), "Official polygon shape differs")
    coords, _, _, present, _, _ = actual
    if prior is None:
        sealed = write_npz(OUT / "oracle" / f"{token}.npz", target_coords=cs, actor_coords=coords, target_present=present)
        info.update(status="target_truth_possible_history_unavailable", oracle_sha256=sealed, target_replay_s=t4-t3)
        write_local(path, info)
        return info
    source_geometry = private_target(prior, actual)
    b_rel, b_yaw = source_geometry[1:3]
    px, pe = replay(original[7:], cache, official)
    t5 = perf_counter()
    contacts, _, probe_s = actor.contact_labels(pe, coords, present)
    combined = np.concatenate((tx, px))
    local = np.concatenate(((combined[:, :, :2] - current[:2]) @ actor.rotation(current[2]),
                             actor.wrap(combined[:, :, 2] - current[2])[..., None]), axis=-1)
    require(np.array_equal(local[:, 0], np.zeros((23, 3))) and np.array_equal(b_rel[0], np.zeros(2)) and b_yaw[0] == 0.,
            "An absolute target coordinate escaped into the public payload")
    blinded = dict(token=np.asarray(token), paths41=local, ego_lwo=official.lwo, prior_xy_lwyaw=prior["phase_xy_lwyaw"],
                   velocity=prior["velocity"], b_relative_xy=b_rel, b_relative_yaw=b_yaw, b_present=present)
    require(set(blinded) == BLIND_FIELDS, "Unexpected evaluated payload")
    public = write_npz(OUT / "blind" / f"{token}.npz", **blinded)
    private = write_npz(OUT / "oracle" / f"{token}.npz", target_coords=cs, actor_coords=coords, target_present=present,
                       probe_coords=pe, actor_current_xy_lwyaw=source_geometry[0])
    target = OUT / "probe-feedback" / f"{token}.json"
    write_local(target, {"token": token, "actions": list(PROBES), "contact": contacts.tolist(), "blind_input_sha256": public})
    info.update(status="sealed", blind_input_sha256=public, oracle_sha256=private, past_count=prior["past_count"],
                probe_feedback_sha256=digest(target), target_replay_s=t4-t3, probe_replay_s=t5-t4, probe_hit_s=probe_s)
    write_local(path, info)
    return info


def collection(roster, follow):
    if follow:
        while not all(p.exists() for p in (CALIBRATION, CONFIRM / "choices-lock.json", CONFIRM / "mixed-menu/candidate-lock.json")):
            sleep(8)
    bound_calibration(read(CALIBRATION))
    canon, hashes, blends = sources(roster)
    official = actor.Official()
    rows = []
    for j, c in enumerate(roster, 1):
        token = c["query"]["token"]
        rows.append(seal_one(c, official, hashes[token], blends[token]))
        if j % 8 == 0 or j == len(roster):
            print(f"Sealed real confirmation execution {j}/{len(roster)}", flush=True)
    write_local(OUT / "collection.json", {"bindings": canon, "calibration_sha256": digest(CALIBRATION), "receipts": rows})


def verified_public(row):
    token = row["token"]
    path = OUT / "blind" / f"{token}.npz"
    require(digest(path) == row["blind_input_sha256"], "Confirmation blind dataset changed")
    with np.load(path, allow_pickle=False) as source:
        require(set(source.files) == BLIND_FIELDS and source["token"].item() == token and source["paths41"].shape == (23, 41, 3),
                "Blind dataset includes unexpected truth-like fields or mismatched time")
        return {k: source[k] for k in source.files}


def verified_probes(row):
    path = OUT / "probe-feedback" / f"{row['token']}.json"
    require(digest(path) == row["probe_feedback_sha256"], "Four probe labels not bound to frozen receipt")
    p = read(path)
    require(p["token"] == row["token"] and p["blind_input_sha256"] == row["blind_input_sha256"] and p["actions"] == list(PROBES),
            "Feedback source changed or contains different actions")
    known = np.asarray(p["contact"], dtype=bool)
    require(known.shape == (4,), "Only four original probe bits are observed")
    return known


def load_index(roster):
    index = read(OUT / "collection.json")
    canon, one, two = sources(roster)
    require(index["bindings"] == canon and index["calibration_sha256"] == digest(CALIBRATION), "Independent receipt binding changed")
    rows = index["receipts"]
    require(len(rows) == len(roster) and all(row["choice_input_sha256"] == one[row["token"]]
            and row["mixed_input_sha256"] == two[row["token"]] for row in rows), "Source and private receipts differ")
    return index


def blind(roster):
    require(not (OUT / "target-truth.json").exists(), "Confirmation labels have already been released")
    index = load_index(roster)
    cal = read(CALIBRATION)
    bound_calibration(cal)
    q = cal["radius_multiplier"]
    outputs = []
    for j, r in enumerate(index["receipts"], 1):
        out = {"token": r["token"], "status": r["status"]}
        if r["status"] == "sealed":
            b = verified_public(r)
            feedback = verified_probes(r)
            phase = b["prior_xy_lwyaw"]
            zero = np.zeros_like(FUTURE_SCALE)
            a_rel = b["velocity"] * T[:, None]
            model = {"A": (a_rel, zero[:, 0], q["A"] * FUTURE_SCALE, np.ones(len(T), dtype=bool)),
                     "B": (b["b_relative_xy"], b["b_relative_yaw"], zero, b["b_present"])}
            budget = {}
            for method, args in model.items():
                radius = q[method] * SCALE
                radius[4] = min(radius[4], np.pi)
                budget[method] = run_pair(b["paths41"], feedback, b["ego_lwo"], phase, radius, BINS, *args)
            t = perf_counter()
            point = nominal_history(b["paths41"][:19], phase, b["ego_lwo"], a_rel)
            out.update(budgets=budget, nominal_history=point, point_seconds=perf_counter()-t,
                       public_sha256=r["blind_input_sha256"], probe_sha256=r["probe_feedback_sha256"])
        outputs.append(out)
        if j % 8 == 0 or j == len(roster):
            print(f"Blind 0/4 labels {j}/{len(roster)}", flush=True)
    path = OUT / "blind-predictions.json"
    if not path.exists():
        write_local(path, {"action_order": list(TARGETS), "labels": {"hit": 1, "clear": -1, "unknown": 0}, "rows": outputs})
    else:
        prior = read(path)
        for saved, fresh in zip(prior["rows"], outputs, strict=True):
            require(saved["token"] == fresh["token"] and saved.get("nominal_history") == fresh.get("nominal_history")
                    and all(saved["budgets"][m][q] == fresh["budgets"][m][q] for m in saved.get("budgets", {})
                            for q in ("labels_zero", "labels_four")), "Rebuilt blind decisions differ")
    actor.freeze(OUT / "blind-lock.json", {"status": "locked_without_confirmation_target_truth", "cases": len(outputs),
        "prior_and_script_inputs": index["bindings"], "calibration_sha256": digest(CALIBRATION), "collection_sha256": digest(OUT / "collection.json"),
        "prediction_sha256": digest(path), "protocol_sha256": digest(PROTOCOL), "code_sha256": actor.bind([Path(__file__), Path(__file__).with_name("natural_observed_prior_sat.py")])})


def release(roster):
    index = load_index(roster)
    lockfile = OUT / "blind-lock.json"
    blind_lock = read(lockfile)
    require(blind_lock["status"] == "locked_without_confirmation_target_truth" and blind_lock["cases"] == len(roster)
            and blind_lock["prediction_sha256"] == digest(OUT / "blind-predictions.json") and blind_lock["protocol_sha256"] == digest(PROTOCOL)
            and blind_lock["collection_sha256"] == digest(OUT / "collection.json"), "No valid causal choice lock")
    q = read(CALIBRATION)["radius_multiplier"]
    actor.Official()
    outputs = []
    for r in index["receipts"]:
        out = {k: r[k] for k in ("token", "session", "risk_class", "status")}
        if "oracle_sha256" not in r:
            outputs.append(out)
            continue
        private = OUT / "oracle" / f"{r['token']}.npz"
        require(digest(private) == r["oracle_sha256"], "Truth detached from sealed footprints")
        with np.load(private, allow_pickle=False) as data:
            hits, first, elapsed = actor.contact_labels(data["target_coords"], data["actor_coords"], data["target_present"])
            out.update(contact=hits.tolist(), first_contact_tick=first.tolist(), direct_geometry_s=elapsed,
                       truth_target_present_steps=int(data["target_present"].sum()))
            if r["status"] == "sealed":
                b = verified_public(r)
                p = verified_probes(r)
                h, _, _ = actor.contact_labels(data["probe_coords"], data["actor_coords"], data["target_present"])
                require(np.array_equal(h,p) and np.array_equal(data["target_present"],b["b_present"]), "Independent probe/occupancy parity failed")
                prior = {"phase_xy_lwyaw": b["prior_xy_lwyaw"], "velocity": b["velocity"]}
                errs = residuals(prior, (data["actor_current_xy_lwyaw"], b["b_relative_xy"], b["b_relative_yaw"], b["b_present"]))
                out.update(errors=errs, covered_trajectory_A=errs["A"] <= q["A"] + 1e-7 and errs["all_steps_present"],
                           covered_motion_A_present_only=errs["A"] <= q["A"] + 1e-7, covered_geometry_B=errs["B"] <= q["B"] + 1e-7)
        outputs.append(out)
    t = OUT / "target-truth.json"
    if not t.exists():
        write_local(t, {"blind_lock_sha256": digest(lockfile), "action_order": list(TARGETS), "rows": outputs})
    else:
        old = read(t)
        require(old["blind_lock_sha256"] == digest(lockfile) and [r.get("contact") for r in old["rows"]] == [r.get("contact") for r in outputs],
                "Confirmation rerun changed a target label")
    print(f"Released held confirmation target truth after all-scene 0/4 lock: {len(outputs)}", flush=True)


def student_export(roster):
    index = load_index(roster)
    lock_path = OUT / "blind-lock.json"
    truth_path = OUT / "target-truth.json"
    truth = read(truth_path)
    require(truth["blind_lock_sha256"] == digest(lock_path), "Student labels require the independent teacher lock")
    source = {r["token"]: r for r in index["receipts"]}
    cursor = []
    for row in truth["rows"]:
        item = {"token": row["token"], "session": row["session"], "risk_class": row["risk_class"], "contact": None}
        if row["status"] == "sealed":
            probe = verified_probes(source[row["token"]]).tolist()
            item["contact"] = [*row["contact"][:7], *probe, *row["contact"][7:]]
            require(len(item["contact"]) == 23, "Student ordered receipt lost a menu element")
        cursor.append(item)
    actor.freeze(OUT / "student-targets.json", {"action_order": [*TARGETS[:7], *PROBES, *MIXED],
        "blind_lock_sha256": digest(lock_path), "target_truth_sha256": digest(truth_path),
        "confirmation_sha256": digest(CONFIRM_INPUT), "rows": cursor})


def drive_interval(groups, numerator, denominator):
    unit = np.unique(groups)
    if not len(unit):
        return None
    a = np.asarray([numerator[groups == g].sum() for g in unit])
    b = np.asarray([denominator[groups == g].sum() for g in unit])
    if not b.sum():
        return None
    weight = np.random.default_rng(60325).multinomial(len(unit), np.full(len(unit), 1 / len(unit)), size=4000)
    valid = weight @ b > 0
    values = (weight @ a)[valid] / (weight @ b)[valid]
    return {"estimate": float(a.sum()/b.sum()), "cluster_percentile_95": np.quantile(values, [.025,.975]).tolist(),
            "valid_resamples": int(valid.sum()), "complete_drives": len(unit)}


def outcome_stats(pred, truth, groups, supported):
    known = pred != UNKNOWN
    mistaken = known & ((pred == HIT) != truth)
    inside = np.broadcast_to(supported[:, None], truth.shape)
    return {**actor.confusion(pred, truth), "covered_cases": int(known.any(1).sum()),
        "covered_hard_positive": int((known & truth).sum()), "definite_wrong_total": int(mistaken.sum()),
        "decided_in_support": int((known & inside).sum()), "errors_in_support": int((mistaken & inside).sum()),
        "decided_out_of_support": int((known & ~inside).sum()), "errors_out_of_support": int((mistaken & ~inside).sum()),
        "coverage_cluster_interval": drive_interval(groups, known.sum(1), np.full(len(groups), truth.shape[1])),
        "positive_recall_cluster_interval": drive_interval(groups, ((pred == HIT)&truth).sum(1), truth.sum(1))}


def added_stats(zero, four, truth, groups):
    new = (zero == UNKNOWN) & (four != UNKNOWN)
    lost = (zero != UNKNOWN) & (four == UNKNOWN)
    both = (zero != UNKNOWN) & (four != UNKNOWN)
    require(np.all(zero[both] == four[both]), "A budget update changed the sign without eliminating all support")
    return {"new_contact_labels": int((new & (four == HIT)).sum()), "new_clear_labels": int((new & (four == SAFE)).sum()),
        "new_correct_contact": int((new & (four == HIT) & truth).sum()), "new_correct_clear": int((new & (four == SAFE) & ~truth).sum()),
        "new_false_contact": int((new & (four == HIT) & ~truth).sum()), "new_false_clear": int((new & (four == SAFE) & truth).sum()),
        "withdrawn_contact": int((lost & (zero == HIT)).sum()), "withdrawn_clear": int((lost & (zero == SAFE)).sum()),
        "paired_coverage_change_cluster_interval": drive_interval(groups, (new.sum(1)-lost.sum(1)), np.full(len(groups), truth.shape[1])),
        "paired_positive_recall_change_cluster_interval": drive_interval(groups, (((four == HIT)&truth).sum(1)-((zero == HIT)&truth).sum(1)), truth.sum(1))}


def picked_scores(row):
    t = row["token"]
    a, b = CONFIRM / "scores" / f"{t}.json", CONFIRM / "mixed-menu/scores" / f"{t}.json"
    if not (a.is_file() and b.is_file()):
        return None
    x, y = read(a), read(b)
    require(x["choices_sha256"] == row["choice_input_sha256"] and x["manifest_sha256"] == digest(CONFIRM_INPUT)
            and y["candidate_sha256"] == row["mixed_input_sha256"] and x["token"] == y["token"] == t,
            "Official responsibility score joins to a different candidate source")
    r = [*x["scores"][:7], *y["scores"]]
    require(tuple(q["candidate_name"] for q in r) == TARGETS, "Official endpoint target layout changed")
    return np.asarray([v["no_at_fault_collisions"] for v in r]), {str(p): digest(p) for p in (a,b)}


def report(roster):
    index = load_index(roster)
    truth_path = OUT / "target-truth.json"
    truth, preds = read(truth_path), read(OUT / "blind-predictions.json")
    lock = OUT / "blind-lock.json"
    require(truth["blind_lock_sha256"] == digest(lock) and read(lock)["prediction_sha256"] == digest(OUT / "blind-predictions.json"),
            "Results no longer bind the full blind lock")
    side = {r["token"]: r for r in index["receipts"]}
    target = {r["token"]: r for r in truth["rows"]}
    pred = {r["token"]: r for r in preds["rows"]}
    official = {r["token"]: picked_scores(r) for r in index["receipts"]}
    groups = {
        "all": (roster, np.arange(19)),
        "closing_lead": ([r for r in roster if r["risk_class"] == "closing_lead"], np.arange(19)),
        "crossing_cut_in": ([r for r in roster if r["risk_class"] == "crossing_cut_in"], np.arange(19)),
        "seven_native_and_retime": (roster, np.arange(7)), "twelve_fixed_mix": (roster, np.arange(7,19)),
    }
    calibration = read(CALIBRATION)
    results = {}
    for label, (selected, columns) in groups.items():
        ids = [c["query"]["token"] for c in selected]
        valid = [t for t in ids if "contact" in target[t]]
        truth_here = [target[t] for t in valid]
        y = np.asarray([r["contact"] for r in truth_here], dtype=bool).reshape(-1,19)[:,columns]
        drives = np.asarray([r["session"] for r in truth_here])
        has_prior = np.asarray([side[t]["status"] == "sealed" for t in valid])
        reported = {"planned_cases": len(ids), "planned_drives": len({session(c) for c in selected}),
                    "available_truth_cases": len(valid), "available_prior_cases": int(has_prior.sum()), "target_candidates": int(y.size),
                    "true_positive": int(y.sum()), "true_negative": int((~y).sum()), "cases_any_contact": int(y.any(1).sum()),
                    "history_box_counts": dict(Counter(str(side[t].get("past_count",0)) for t in valid)),
                    "actual_target_absent_before_end": sum(r["truth_target_present_steps"] < 41 for r in truth_here), "teacher": {}}
        for method, key in (("A", "covered_trajectory_A"), ("B", "covered_geometry_B")):
            supported = np.asarray([r.get(key, False) for r in truth_here])
            a = np.asarray([pred[t].get("budgets",{}).get(method,{}).get("labels_zero",[0]*19) for t in valid], dtype=np.int8).reshape(-1,19)[:,columns]
            b = np.asarray([pred[t].get("budgets",{}).get(method,{}).get("labels_four",[0]*19) for t in valid], dtype=np.int8).reshape(-1,19)[:,columns]
            assessed = [pred[t]["budgets"][method] for t in valid if "budgets" in pred[t]]
            s0, s4 = outcome_stats(a, y, drives, supported), outcome_stats(b, y, drives, supported)
            require(s0["errors_in_support"] == s4["errors_in_support"] == 0, "Support-conditional label contradicted the independently observed geometry")
            reported["teacher"][method] = {"zero": s0, "four": s4, "increment": added_stats(a,b,y,drives),
                "actual_geometry_in_support": int(supported.sum()), "actual_geometry_denominator": int(len(supported)),
                "support_coverage_cluster_interval": drive_interval(drives, supported.astype(int), np.ones(len(drives))),
                "true_positives_in_support": int(y[supported].sum()),
                "no_cells_after_four": sum(r["support_cells_four"] == 0 for r in assessed),
                "development_median_standardized_error": float(np.median([r[method] for r in calibration["rows"]])),
                "confirmation_median_standardized_error": float(np.median([r["errors"][method] for r in truth_here if "errors" in r])) if has_prior.any() else None}
        point = np.asarray([pred[t].get("nominal_history",[0]*19) for t in valid], dtype=np.int8).reshape(-1,19)[:,columns]
        reported["nominal_history_point"] = outcome_stats(point, y, drives, has_prior)
        clear = np.full_like(point,SAFE)
        reported["always_clear"] = outcome_stats(clear, y, drives, has_prior)
        reported["A_only_present_tick_motion_in_support"] = sum(r.get("covered_motion_A_present_only",False) for r in truth_here)
        pairs = [(np.asarray(r["contact"])[columns], official[r["token"]][0][columns] < 1) for r in truth_here if official[r["token"]] is not None]
        reported["target_vs_official_responsibility"] = actor.compare_endpoints(pairs)
        reported["query_cost"] = {
            "shared_cost_by_stage": {key: actor.cost([side[t][key] for t in valid if key in side[t]]) for key in
                ("history_load_s","official_cache_load_s","target_geometry_extract_s","target_replay_s","probe_replay_s","probe_hit_s")},
            "known_true_shape_direct_overlap_s": actor.cost([r["direct_geometry_s"] for r in truth_here]),
            "four_probe_cost_total_s": actor.cost([side[t]["probe_replay_s"] + side[t]["probe_hit_s"] for t in valid if side[t]["status"]=="sealed"]),
            "point_physics_cost": actor.cost([pred[t]["point_seconds"] for t in valid if "point_seconds" in pred[t]]),
            "method_s": {m: {"zero_solver_only": actor.cost([pred[t]["budgets"][m]["zero_solver_seconds"] for t in valid if "budgets" in pred[t]]),
                             "four_solver_plus_target_replays_and_probe_cost": actor.cost([
                                 side[t]["history_load_s"]+side[t]["official_cache_load_s"]+side[t]["target_replay_s"] +
                                 side[t]["probe_replay_s"]+side[t]["probe_hit_s"]+pred[t]["budgets"][m]["zero_solver_seconds"]+
                                 pred[t]["budgets"][m]["four_extra_solver_seconds"] + (side[t]["target_geometry_extract_s"] if m=="B" else 0.)
                                 for t in valid if "budgets" in pred[t]]),
                             "zero_solver_plus_shared_target_replays": actor.cost([
                                 side[t]["history_load_s"]+side[t]["official_cache_load_s"]+side[t]["target_replay_s"]+
                                 pred[t]["budgets"][m]["zero_solver_seconds"]+(side[t]["target_geometry_extract_s"] if m=="B" else 0.)
                                 for t in valid if "budgets" in pred[t]])} for m in ("A","B")},
            "incremental_probe_queries_per_available_scene": 4,
            "past_box_sensor_perception_cost": "Annotated boxes supplied externally; no detector cost measured",
            "future_script_cost_scope": "B script from benchmark cache",
        }
        results[label] = reported
    matched = {k: v[1] for k,v in official.items() if v is not None}
    write_local(OUT / "summary.json", {"confirmation_sha256": digest(CONFIRM_INPUT), "calibration_sha256": digest(CALIBRATION),
        "blind_lock_sha256": digest(lock), "truth_sha256": digest(truth_path), "official_paired_cases": len(matched),
        "official_pair_hashes": matched, "populations": results})
    main = results["all"]
    print({"cases":main["available_truth_cases"],"drives":main["planned_drives"],"positive":main["true_positive"],
        "A_increment":main["teacher"]["A"]["increment"],"B_increment":main["teacher"]["B"]["increment"],
        "official_paired":len(matched)}, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("collect","blind","release","student","report"))
    ap.add_argument("--follow", action="store_true")
    a = ap.parse_args()
    check_protocol()
    cases = bound_confirmation()
    if a.stage == "collect":
        collection(cases,a.follow)
    elif a.stage == "report" and a.follow:
        report(cases)
        while not all((CONFIRM / folder / f"{r['query']['token']}.json").is_file() for r in cases for folder in ("scores","mixed-menu/scores")):
            sleep(8)
        report(cases)
    else:
        {"blind":blind,"release":release,"student":student_export,"report":report}[a.stage](cases)


if __name__ == "__main__":
    main()
