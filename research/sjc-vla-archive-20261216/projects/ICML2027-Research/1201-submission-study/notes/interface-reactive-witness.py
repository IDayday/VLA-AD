"""Generate a straight-lane three-vehicle falsifier with nuPlan's IDM kernel.

Run from any directory: python -B path/to/interface-reactive-witness.py
The sampler uses purpose-built rectilinear geometry and a scripted front vehicle.
It calls the unmodified Motional solver and makes no logged-scenario claims.
"""

import hashlib
import json
import sys
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
ENGINE = PACKAGE / "env" / "engine-nuplan"
sys.path.insert(0, str(ENGINE))

from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState, IDMLeadAgentState


STEP = 0.1
N_STEPS = 24
LENGTH = 4.5
EGO_SPEED = 9.5


def simulate(front_acceleration, replay_background=None):
    """Return full pre-defined horizon; a first-hit score uses only its prefix."""
    policy = IDMPolicy(15.0, 2.0, 1.3, 2.0, 4.0)
    ego_x, background_x, front_x = 0.0, 10.0, 24.0
    background_speed, front_speed = 8.0, 8.0
    trace = []
    for frame in range(N_STEPS + 1):
        trace.append(
            {
                "frame": frame,
                "time_s": round(frame * STEP, 2),
                "ego_x": ego_x,
                "front_x": front_x,
                "background_x": background_x,
                "front_speed": front_speed,
                "background_speed": background_speed,
                "ego_front_margin_m": abs(front_x - ego_x) - LENGTH,
                "ego_background_margin_m": abs(background_x - ego_x) - LENGTH,
            }
        )
        if frame == N_STEPS:
            break
        if replay_background is None:
            # On one aligned straight lane the polygon-to-polygon distance is
            # center separation minus the two half lengths. Use the exact
            # local-progress convention used by IDMAgent.propagate.
            gap_m = max(0.0, front_x - background_x - LENGTH)
            lead = IDMLeadAgentState(progress=gap_m, velocity=front_speed, length_rear=0)
            follower = IDMAgentState(progress=0.0, velocity=background_speed)
            step = policy.solve_forward_euler_idm_policy(follower, lead, STEP)
            background_x += step.progress
            background_speed = max(0.0, step.velocity)
        else:
            next_state = replay_background[frame + 1]
            background_x = next_state["background_x"]
            background_speed = next_state["background_speed"]
        ego_x += STEP * EGO_SPEED
        front_x += STEP * front_speed
        if frame >= 3:
            front_speed = max(0.0, front_speed + STEP * front_acceleration)
    return trace


def summarize(trace):
    result = {}
    for actor in ["front", "background"]:
        key = f"ego_{actor}_margin_m"
        contacts = [point for point in trace if point[key] <= 0]
        result[actor] = {
            "hit": bool(contacts),
            "first_hit_s": contacts[0]["time_s"] if contacts else None,
            "min_margin_m_over_scripted_horizon": min(point[key] for point in trace),
        }
    return result


def main():
    traces = {name: simulate(acc) for name, acc in [("slow", -3.0), ("fast", 3.0)]}
    replay = traces["fast"]
    traces["slow_exogenous"] = simulate(-3.0, replay)
    traces["fast_exogenous"] = simulate(3.0, replay)
    summary = {name: summarize(trace) for name, trace in traces.items()}
    assert traces["fast"][:4] == traces["slow"][:4]
    assert not any(row["front"]["hit"] for row in summary.values())
    assert summary["slow"]["background"]["hit"]
    assert not summary["fast"]["background"]["hit"]
    assert summary["slow_exogenous"]["background"] == summary["fast_exogenous"]["background"]
    assert not summary["fast_exogenous"]["background"]["hit"]
    solver = ENGINE / "nuplan/planning/simulation/observation/idm/idm_policy.py"
    output = {
        "engine": {
            "source": "https://github.com/motional/nuplan-devkit/blob/ce3c323af01c0d7ec5672f7832ef53f9c679aab0/nuplan/planning/simulation/observation/idm/idm_policy.py",
            "solver_sha256": hashlib.sha256(solver.read_bytes()).hexdigest(),
            "scope": "official IDM numerical kernel; constructed straight-lane scenario and contact monitor",
        },
        "protocol": {
            "all_lengths_m": LENGTH,
            "ego_speed_mps": EGO_SPEED,
            "steps": N_STEPS,
            "dt_s": STEP,
            "front_acceleration_after_0_3_s_mps2": {"slow": -3, "fast": 3},
            "failure": "same-lane longitudinal rectangles intersect at a sampled time",
            "exogenous_control": "reuse only fast-world background positions and velocities in both worlds",
        },
        "summary": summary,
        "traces": traces,
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
