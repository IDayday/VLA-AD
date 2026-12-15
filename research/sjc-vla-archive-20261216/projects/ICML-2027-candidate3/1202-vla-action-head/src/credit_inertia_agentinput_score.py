"""Generate native EC masks and paired protocol diagnostics for the official AgentInput."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np

from credit_inertia import CACHE, EVIDENCE, SOURCE, Tracker, choose, identity, load_menu, publish, read, shift
from credit_inertia_agentinput import COMMAND_GRID_SECONDS, FIXED_STRENGTH, OVERLAP_STEPS, prefix_states, tracker_state
from credit_inertia_agentinput_export import BASE, SCOPES, load_arrays, pack, requests
from credit_inertia_ec import strict_mask, write
from credit_inertia_formal_data import SELECTED, frame_window, locked, vehicle_schedule
from tracking_geometry import load_vocabulary


POLICIES = ("base", "history-previous-vla")
DEVELOPMENT = ("TRAIN-fixture", "TRAIN-audit", "TUNE-dev")


def initialize():
    global TRACKER
    TRACKER = Tracker()


def masks(i):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    candidates = MENU["ids"][i]
    score = MENU["base"][i]
    local = OBSERVED["local"][i]
    prior_id = int(OBSERVED["previous_action_id"][i])
    tracked = TRACKER.run(tracker_state(local[-1]), TRACKER.vocabulary[candidates])
    check = 0
    if prior_id >= 0:
        earlier = TRACKER.run(tracker_state(local[-2], prior=True), TRACKER.vocabulary[prior_id:prior_id + 1])
        compatible = TRACKER.comfort_matrix(earlier, tracked, OVERLAP_STEPS)[0]
        if i < 20:
            # Invoke the official boolean function independently for all 64 menu slots.
            a = np.repeat(earlier[:, OVERLAP_STEPS:], len(candidates), axis=0)
            b = tracked[:, :-OVERLAP_STEPS]
            overlap = np.arange(b.shape[1]) * COMMAND_GRID_SECONDS
            np.testing.assert_array_equal(compatible, TRACKER.comfort.ego_is_two_frame_extended_comfort(a, b, overlap))
            check = len(candidates)
    else:
        compatible = np.ones(len(candidates), dtype=bool)
    slots = [choose(score, None, 0.), choose(score, compatible, FIXED_STRENGTH)]
    motion = tracked[slots]
    min_ax = motion[:, 1:11, StateIndex.ACCELERATION_X].min(axis=1)
    arc = np.linalg.norm(np.diff(motion[:, :, :2], axis=1), axis=-1).sum(axis=1)
    return compatible, candidates[slots], min_ax, arc, check


def old_archive(scope, tokens):
    if scope == "TUNE-dev":
        old_folder, old_prior = CACHE / "TUNE-dev/current", CACHE / "TUNE-dev/previous/previous.npz"
    elif scope == "TRAIN-fixture":
        old_folder, old_prior = SOURCE / "fixture", CACHE / "history-fixture/previous.npz"
    else:
        old_folder, old_prior = SOURCE / "TRAIN", CACHE / "train-history-audit/previous.npz"
    old = load_menu(old_folder)
    prior = load_arrays(old_prior)
    if prior["token"].tolist() != tokens:
        raise ValueError("Raw sensor window predecessors have different recorded requests")
    index = {token: i for i, token in enumerate(old["token"])}
    subset = [index[token] for token in tokens]
    return {key: values[subset] for key, values in old.items()}, prior


def compare_one(i):
    from vlm_prefix import observations

    row = ROWS[i]
    _, raw = frame_window(row)
    ticks, _ = vehicle_schedule(row, raw)
    old_ids = OLD_MENU["ids"][i]
    new_ids = MENU["ids"][i]
    old_scores = OLD_MENU["base"][i]
    old_id = int(OLD_PRIOR["action_id"][i])
    new_id = int(OBSERVED["previous_action_id"][i])
    old_states = TRACKER.run(ticks[-1], TRACKER.vocabulary[old_ids])
    old_bits, valid = strict_mask(TRACKER, ticks, old_states, old_id, OLD_PRIOR["previous_token"][i])
    old_choice = old_ids[choose(old_scores, old_bits, FIXED_STRENGTH)]
    common, a, b = np.intersect1d(old_ids, new_ids, assume_unique=True, return_indices=True)
    difference = int((old_bits[a] != NEW_BITS[i, b]).sum())
    local = OBSERVED["local"][i]
    _, _, old_aux = observations(raw)
    _, _, new_aux = observations(prefix_states(local))
    delta = np.abs(old_aux - new_aux)
    geometry_difference, geometry_total = 0, 0
    if valid:
        # Keep action IDs and previous command fixed; only tracker state/frame/clock changes.
        prior = TRACKER.run(tracker_state(local[-2], prior=True), TRACKER.vocabulary[old_id:old_id + 1])
        current = TRACKER.run(tracker_state(local[-1]), TRACKER.vocabulary[old_ids])
        fixed_bits = TRACKER.comfort_matrix(prior, current, OVERLAP_STEPS)[0]
        geometry_difference = int((fixed_bits != old_bits).sum())
        geometry_total = len(old_ids)
    return (bool(np.array_equal(old_ids, new_ids)), len(common), difference, geometry_difference,
            geometry_total, valid, new_id >= 0, old_id, new_id, int(OLD_MENU["chosen"][i]),
            int(old_choice), shift(ticks[-2], ticks[-1]), int(np.count_nonzero(delta)),
            float(delta.max()), float(np.abs(old_scores[a] - MENU["base"][i, b]).max(initial=0)))


def comparisons(scope, obs, new_actions, workers):
    global ROWS, OLD_MENU, OLD_PRIOR
    ROWS = requests(scope)
    tokens = MENU["token"].tolist()
    OLD_MENU, OLD_PRIOR = old_archive(scope, tokens)
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        values = list(pool.map(compare_one, range(len(tokens)), chunksize=16))
    keys = ("ordered_menu_exact", "shared_actions", "shared_ec_mismatch", "fixed_menu_prior_ec_mismatch",
            "fixed_menu_prior_ec_total", "raw_reference_available", "agentinput_reference_available",
            "raw_previous_action", "agentinput_previous_action", "raw_base_action", "raw_strict_action",
            "raw_overlap_steps", "current_aux_changed_elements", "current_aux_max_error", "shared_base_score_max_error")
    data = {key: np.asarray(column) for key, column in zip(keys, zip(*values, strict=True), strict=True)}
    audit = load_arrays(obs / "audit.npz")
    data.update(audit)
    data["agentinput_base_action"], data["agentinput_strict_action"] = new_actions.T
    if scope == "TUNE-dev":
        old_mask = load_arrays(CACHE / "TUNE-dev/strict-ec/menu-ec.npz")
        np.testing.assert_array_equal(old_mask["has_reference"], data["raw_reference_available"])
        archived = load_arrays(CACHE / "TUNE-dev/predictions/history-previous-vla-b0050.npz")
        np.testing.assert_array_equal(archived["action_id"], data["raw_strict_action"])
    comparable = data["raw_reference_available"] & data["agentinput_reference_available"]
    gap_rows = ~data["raw_dev_clock_valid"] | (data["raw_overlap_steps"] != OVERLAP_STEPS)
    strict_diff = data["raw_strict_action"] != data["agentinput_strict_action"]
    stats = {"status": "PASS", "scope": scope, "rows": len(tokens),
             "ordered_menus_exact": int(data["ordered_menu_exact"].sum()),
             "menus_same_membership": int((data["shared_actions"] == 64).sum()),
             "shared_actions": int(data["shared_actions"].sum()), "total_menu_slots": len(tokens) * 64,
             "shared_ec_mismatch": int(data["shared_ec_mismatch"].sum()),
             "fixed_menu_and_reference_ec_mismatch": int(data["fixed_menu_prior_ec_mismatch"].sum()),
             "fixed_menu_and_reference_ec_total": int(data["fixed_menu_prior_ec_total"].sum()),
             "both_reference_available": int(comparable.sum()),
             "reference_availability_changed": int((data["raw_reference_available"] != data["agentinput_reference_available"]).sum()),
             "previous_actions_differ_compared": int(((data["raw_previous_action"] != data["agentinput_previous_action"]) & comparable).sum()),
             "base_actions_differ": int((data["raw_base_action"] != data["agentinput_base_action"]).sum()),
             "strict_actions_differ": int(strict_diff.sum()), "raw_gap_or_nonfive_step_rows": int(gap_rows.sum()),
             "raw_gap_or_nonfive_step_rows_with_action_change": int((gap_rows & strict_diff).sum()),
             "raw_formal_missing_three_clock_transitions": int((~data["raw_formal_clock_valid"]).sum()),
             "raw_offgrid_observed_span_rows": int(np.any(data["raw_elapsed_us"] != 500_000, axis=1).sum()),
             "current_aux_rows_differ": int((data["current_aux_changed_elements"] > 0).sum()),
             "current_aux_max_error": float(data["current_aux_max_error"].max()),
             "shared_base_score_max_error": float(data["shared_base_score_max_error"].max()),
             "current_prompt_differs": int(data["current_prompt_differs"].sum()),
             "previous_prompt_differs": int(data["previous_prompt_differs"].sum())}
    path = obs / "raw-window-comparison.npz"
    pack(path, **data)
    stats["comparison_sha256"] = identity(path)
    publish(EVIDENCE.parent / "agentinput-inertia-v1" / f"{scope}-raw-window-comparison.json", stats)


def run(scope, workers):
    global MENU, OBSERVED, NEW_BITS
    if locked()[1]["policies"]["history-previous-vla"]["beta"] != FIXED_STRENGTH:
        raise ValueError("The locked regular-protocol beta must remain .005")
    directory = BASE / scope
    current = directory / "current"
    obs = directory / "observation"
    proof = read(obs / "PASS.json")
    source = obs / "observed.npz"
    meta = obs / "audit.npz"
    if (proof["status"] != "PASS" or proof["contract"]["scope"] != scope or
            proof["source_sha256"] != identity(source) or proof["audit_sha256"] != identity(meta) or
            proof["current_menu_sha256"] != identity(current / "menu.npz")):
        raise ValueError("Unofficial source of AgentInput observations")
    MENU = load_menu(current)
    OBSERVED = load_arrays(source)
    tokens = MENU["token"]
    for key in ("token", "indices"):
        np.testing.assert_array_equal(MENU[key], OBSERVED[key])
    priors = OBSERVED["previous_action_id"]
    if (priors < -1).any() or (priors >= 8192).any() or OBSERVED["local"].shape != (len(tokens), 4, 11):
        raise ValueError("Malformed official observation replay")
    if workers == 1:
        initialize()
        result = list(map(masks, range(len(tokens))))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize,
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            result = list(pool.map(masks, range(len(tokens)), chunksize=16))
    bits, actions, accel, arc, checked = zip(*result, strict=True)
    NEW_BITS = np.stack(bits)
    action = np.stack(actions)
    with_reference = priors >= 0
    np.testing.assert_array_equal(action[:, 0], MENU["chosen"])
    np.testing.assert_array_equal(action[~with_reference, 0], action[~with_reference, 1])
    strict = directory / "strict-ec"
    write(strict, scope, MENU["ids"], NEW_BITS, with_reference, tokens, OBSERVED["previous_token"], priors,
          current / "menu.npz", source)
    publish(strict / "PROTOCOL.json", {"status": "PASS", "protocol": "official AgentInput", "strength": FIXED_STRENGTH,
            "reference_interval_s": .5, "ec_receipt_sha256": identity(strict / "PASS.json"),
            "observation_receipt_sha256": identity(obs / "PASS.json"), "official_boolean_bits_checked": int(sum(checked))})
    out = directory / "predictions"
    out.mkdir(exist_ok=True)
    vocabulary = load_vocabulary()
    prediction = []
    for j, name in enumerate(POLICIES):
        path = out / f"{name}.npz"
        pack(path, token=tokens, action_id=action[:, j], poses=vocabulary[action[:, j]].astype(np.float32),
             interval=COMMAND_GRID_SECONDS)
        prediction.append({"name": name, "path": str(path), "interval": COMMAND_GRID_SECONDS})
    publish(out / "POLICIES.json", {"policies": prediction})
    log = out / "motion.npz"
    pack(log, token=tokens, policy=np.array(POLICIES), action_id=action,
         min_ax_first_second=np.stack(accel), executed_arc_m_4s=np.stack(arc), observed_ax=OBSERVED["local"][:, -1, 5])
    if scope in DEVELOPMENT:
        comparisons(scope, obs, action, workers)
    publish(out / "PASS.json", {"status": "PASS", "scope": scope, "rows": len(tokens), "strict_beta": FIXED_STRENGTH,
            "frozen_beta_source_sha256": identity(SELECTED), "motion_sha256": identity(log),
            "reference_support": {"base": 0, "history-previous-vla": int(with_reference.sum())},
            "strict_ec_receipt_sha256": identity(strict / "PASS.json"),
            "observation_receipt_sha256": identity(obs / "PASS.json"),
            "policy_manifest_sha256": identity(out / "POLICIES.json")})
    print(f"{scope} official AgentInput: {len(tokens)} K64 menus; {sum(checked)} EC bits checked natively", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, required=True)
    parser.add_argument("--workers", type=int, default=44)
    args = parser.parse_args()
    if not 1 <= args.workers <= 56:
        parser.error("Use 1–56 CPU workers")
    run(args.scope, args.workers)
