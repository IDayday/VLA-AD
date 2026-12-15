"""Active foreground transport and shared background inference from native receipts."""

from time import monotonic

import numpy as np

import motion_label_transport as geo
from motion_label_transport_extended import use_wide_grid


N_PROBES = 2
HORIZON = 16
WORLDS = range(2)
TARGETS = range(N_PROBES, 7)
TARGET_CELLS = tuple((world, action) for action in TARGETS for world in WORLDS)
PROBE_CELLS = tuple((world, action) for action in range(N_PROBES) for world in WORLDS)
ROUTE_MARGIN_M = 1e-6


def route_proof(ego_xyz, camera_xy):
    """Exclude a native goal before allowing any inferred outcome for an action.

    Nearest-camera route completion is (index+1)/(num_cameras*0.9). A near-tie
    is ambiguous regardless of upstream index tie-breaking. The state at time
    zero is restored by the driver and is outside the native step window.
    """
    ego_xyz, camera_xy = np.asarray(ego_xyz), np.asarray(camera_xy)
    if (ego_xyz.shape != (7, HORIZON + 1, 2) or camera_xy.ndim != 2 or camera_xy.shape[1] != 2
            or len(camera_xy) < 2 or not np.isfinite(ego_xyz).all() or not np.isfinite(camera_xy).all()):
        raise ValueError("Unexpected native route camera or candidate XY shape")
    goal = np.arange(1, len(camera_xy) + 1) / (len(camera_xy) * 0.9) >= 1
    distance = np.linalg.norm(ego_xyz[:, 1:, None] - camera_xy, axis=-1)
    separation = distance[:, :, goal].min(axis=2) - distance[:, :, ~goal].min(axis=2)
    safe = np.all(separation > ROUTE_MARGIN_M, axis=1)
    return safe, separation


def get_observation(trace):
    """Use only executed native event flags and clock. Early background does not label A."""
    rows = trace["steps"]
    if not rows or len(rows) > HORIZON:
        raise ValueError("Native oracle returned an invalid observation duration")
    terminal = rows[-1]
    if terminal["truncated"] or any(r["terminated"] or r["truncated"] for r in rows[:-1]):
        raise ValueError("Native oracle returned a truncated or internally terminated trace")
    front = any(r["front"] for r in rows)
    background = any(r["background"] or r["offroute"] for r in rows)
    success = bool(terminal["route_success"])
    if bool(terminal["terminated"]) != (front or background or success) or not terminal["terminated"] and len(rows) != HORIZON:
        raise ValueError("Native oracle ended inconsistently with its reported event flags")
    expected_reward = 1000 if success else -50 if terminal["offroute"] else -100 if front or background else 0
    if terminal["reward"] != expected_reward:
        raise ValueError("Native oracle reward precedence changed")
    return {"a": geo.HIT if front else geo.SAFE if len(rows) == HORIZON else geo.UNKNOWN,
            "b": geo.HIT if background else geo.SAFE if len(rows) == HORIZON else geo.UNKNOWN,
            "failed": bool((front or background) and not success), "route_success": success,
            "last_observed_step": len(rows), "first_foreground": next((r["step"] for r in rows if r["front"]), None),
            "first_background": next((r["step"] for r in rows if r["background"]), None),
            "first_offroute": next((r["step"] for r in rows if r["offroute"]), None)}


def exhaustive(query):
    """Ask all 10 target cells in a fixed order."""
    labels = {}
    for cell in TARGET_CELLS:
        observed = query(*cell, "exhaustive")
        labels[cell] = (None, "oracle_refused") if observed is None else (observed["failed"], "native_query")
    return {"labels": labels, "anomalies": [], "setup_s": 0.0}


def sparse(query, paths, speeds, ego_xyz, camera_xy):
    """Choose native queries using only this strategy's own observations."""
    setup_at = monotonic()
    use_wide_grid()
    states = geo.geometry_states(paths, speeds)
    no_goal, separation = route_proof(ego_xyz, camera_xy)
    setup_elapsed = monotonic() - setup_at
    alive = np.ones(states.shape[-1], dtype=bool)
    shared_b = np.zeros(len(paths), dtype=np.int8)
    known = {}
    attempted = set()
    anomalies = []
    state_history = []

    def observe(cell, reason):
        world, action = cell
        attempted.add(cell)
        predicted_a = int(geo.certify(states[world, action], alive)) if alive.any() else geo.UNKNOWN
        got = query(world, action, reason)
        if got is None:
            anomalies.append({"cell": cell, "reason": "oracle_refused"})
            return
        known[cell] = got
        if no_goal[action] and got["route_success"]:
            anomalies.append({"cell": cell, "reason": "unexpected_route_completion"})
        a, b = got["a"], got["b"]
        if a != geo.UNKNOWN:
            if predicted_a == -a:
                anomalies.append({"cell": cell, "reason": "geometric_certificate_contradicted", "certified_a": predicted_a,
                                  "observed_a": a})
            alive[:] &= states[world, action] != -a
            if not alive.any():
                anomalies.append({"cell": cell, "reason": "empty_compatible_geometry"})
        if b != geo.UNKNOWN and not got["route_success"]:
            if shared_b[action] == -b:
                anomalies.append({"cell": cell, "reason": "shared_background_contradicted", "prior_b": int(shared_b[action]),
                                  "observed_b": b})
            shared_b[action] = b
        state_history.append({"cell": cell, "reason": reason, "a": a, "b": b, "certified_a_before": predicted_a,
                              "remaining_geometry_cells": int(alive.sum())})

    for cell in PROBE_CELLS:
        observe(cell, "initial_native_probe")

    def label(cell, prediction):
        world, action = cell
        if cell in known:
            return known[cell]["failed"], "native_query"
        if not anomalies and no_goal[action]:
            if prediction[world, action] == geo.HIT:
                return True, "certified_foreground_contact"
            if shared_b[action] == geo.HIT:
                return True, "observed_shared_background_failure"
            if prediction[world, action] == geo.SAFE and shared_b[action] == geo.SAFE:
                return False, "certified_foreground_clear_and_observed_shared_background_clear"
        return None, "oracle_refused" if cell in attempted else "unresolved"

    while True:
        prediction = geo.certify(states, alive)
        labels = {cell: label(cell, prediction) for cell in TARGET_CELLS}
        unresolved = [cell for cell in TARGET_CELLS if labels[cell][0] is None and cell not in attempted]
        if not unresolved:
            return {"labels": labels, "anomalies": anomalies, "setup_s": setup_elapsed,
                    "grid_size": states.shape[-1], "history": state_history, "final_grid_cells": int(alive.sum()),
                    "route_proof": [{"available": bool(ok), "min_goal_vs_other_distance_m": float(d.min()),
                                     "potential_success_steps": (np.flatnonzero(d <= ROUTE_MARGIN_M) + 1).tolist()}
                                    for ok, d in zip(no_goal, separation, strict=True)]}
        safe_for_b = [cell for cell in unresolved if no_goal[cell[1]] and not shared_b[cell[1]]
                      and prediction[cell] == geo.SAFE]
        if anomalies:
            chosen, reason = unresolved[0], "fallback_after_anomaly"
        elif safe_for_b:
            chosen, reason = safe_for_b[0], "certified_foreground_clear_measure_shared_background"
        else:
            priority = [cell for cell in unresolved if no_goal[cell[1]]]
            if priority:
                def split(cell):
                    domain = states[cell][alive]
                    return min(np.count_nonzero(domain == geo.HIT), np.count_nonzero(domain == geo.SAFE))

                chosen, reason = max(priority, key=split), "maximum_geometric_split"
            else:
                chosen, reason = unresolved[0], "route_success_possible_native_required"
        observe(chosen, reason)
