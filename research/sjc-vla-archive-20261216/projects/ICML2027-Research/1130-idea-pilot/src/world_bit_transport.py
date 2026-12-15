"""Certificate for complete Boolean outcomes from foreground sets and latent common B."""

import json
import sys

import numpy as np

import motion_label_transport as geometry
from motion_label_transport_extended import use_wide_grid


TOLERANCE_M = 0.001


def model(paths, speeds):
    use_wide_grid()
    geometry.EPS = TOLERANCE_M
    return geometry.geometry_states(np.asarray(paths), np.asarray(speeds))


def geometry_domain(states, eligible, outcomes):
    """Return admissible shared or local θ and candidate-wise possible background bits."""
    can_background_pass = np.ones(states.shape[1:], dtype=bool)
    can_background_fail = np.ones(len(eligible), dtype=bool)
    for (world, action), bit in outcomes.items():
        if bit is None or not eligible[action]:
            continue
        # B=0 matches exactly the conservative set of foreground values. B=1 cannot match y=0.
        can_background_pass[action] &= states[world, action] != (geometry.SAFE if bit else geometry.HIT)
        if not bit:
            can_background_fail[action] = False
    allowed_theta = can_background_pass | can_background_fail[:, None]
    return allowed_theta, can_background_pass, can_background_fail


def policy(states, eligible, query, shared, ordering):
    """Resolve only universally identical y values; otherwise issue one fresh query."""
    eligible = np.asarray(eligible, dtype=bool)
    if states.ndim != 3 or states.shape[:2] != (2, len(eligible)) or not states.shape[-1]:
        raise ValueError("Expected a nonempty [world, action, geometry-cell] array")
    if ordering not in ("fixed", "safe_first"):
        raise ValueError("Unexpected target query order")
    cells = tuple((w, a) for a in range(len(eligible)) for w in range(2))
    observed = {}
    events = []
    anomalies = []
    fallback = False
    while True:
        allowed, possible_b0, possible_b1 = geometry_domain(states, eligible, observed)
        theta = np.broadcast_to(allowed.all(axis=0), allowed.shape) if shared else allowed
        count = np.count_nonzero(theta, axis=1)
        invalid = np.flatnonzero(count == 0).tolist()
        if invalid and not fallback:
            fallback = True
            anomalies.append({"type": "no_feasible_geometry_and_background", "actions": invalid,
                              "queries_before_fallback": len(events)})
        undecided, labels = [], []
        for w, a in cells:
            c = (w, a)
            if c in observed:
                labels.append({"world": w, "action": a, "failed": observed[c],
                               "source": "native_query" if observed[c] is not None else "oracle_refused"})
                continue
            if not eligible[a] or fallback:
                undecided.append((c, -1.0, -1.0, False))
                continue
            b0 = theta[a] & possible_b0[a]
            can_fail = possible_b1[a] or np.any(b0 & (states[w, a] != geometry.SAFE))
            can_pass = b0 & (states[w, a] != geometry.HIT)
            if bool(can_pass.any()) != bool(can_fail):
                labels.append({"world": w, "action": a, "failed": bool(can_fail), "source": "universal_feasible_set"})
                continue
            if not can_pass.any():
                raise ValueError("A feasible geometry offered no outcome for an eligible cell")
            safe_support = np.count_nonzero(can_pass) / count[a]
            definite_safe_support = np.count_nonzero(b0 & (states[w, a] == geometry.SAFE)) / count[a]
            undecided.append((c, float(definite_safe_support), float(safe_support), not bool(possible_b1[a])))
        if not undecided:
            return {"labels": labels, "events": events, "anomalies": anomalies, "final_geometry_cells_per_action": count.tolist()}
        chosen = undecided[0] if fallback or ordering == "fixed" else max(undecided, key=lambda item: item[1:])
        w, a = chosen[0]
        outcome = query(w, a)
        if outcome is not None and type(outcome) is not bool:
            raise ValueError("Oracle response must contain only one Boolean or a refusal")
        observed[w, a] = outcome
        events.append({"world": w, "action": a, "failed": outcome, "eligible_for_inference": bool(eligible[a]),
                       "remaining_geometry_cells": int(count[a])})
        if outcome is None:
            anomalies.append({"type": "oracle_refused", "world": w, "action": a})
            fallback = True


def worker():
    supplied = json.loads(sys.stdin.readline())
    if set(supplied) != {"local_xy_yaw", "intervention_speeds_m_s", "route_success_excluded"}:
        raise ValueError("Teacher startup I/O contains fields outside the frozen public packet")
    x, speed, eligible = supplied["local_xy_yaw"], supplied["intervention_speeds_m_s"], supplied["route_success_excluded"]
    states = model(x, speed)

    def ask(w, a):
        print(json.dumps({"ask": [w, a]}, separators=(",", ":")), flush=True)
        response = json.loads(sys.stdin.readline())
        if response is not None and type(response) is not bool:
            raise ValueError("The native oracle disclosed fields other than y")
        return response

    print(json.dumps({"result": policy(states, eligible, ask, shared=True, ordering="safe_first")},
                     separators=(",", ":")), flush=True)


if __name__ == "__main__":
    worker()
