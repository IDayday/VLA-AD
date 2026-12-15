"""Paired counterfactual first commands on frozen HUGSIM RL states."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

TASK = Path(__file__).resolve().parents[2]
HUG = TASK / "logs/hug"
SOURCE = HUG / "h81-a1"
CLOCK = HUG / "clock81-a1/frozen-code/method.py"
FROZEN = SOURCE / "frozen-code"
DEST = TASK / "results/hug/controller-command-replay"
UPSTREAM = Path("/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation")
VENDOR = UPSTREAM / "vendor/HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e"
CORRECTION = UPSTREAM / "frozen_code/r006/hg_controller_diagnosis.py"
WHEEL_CONFIG = VENDOR / "configs/sim/kinematic.yaml"

sys.path[:0] = [str(FROZEN), str(CORRECTION.parent), str(VENDOR), str(TASK / "src")]
os.environ["HUG_FACTOR_FROZEN"] = str(FROZEN)
from analyze import summarize
from hg_controller_diagnosis import corrected_control
from hug.pace.project import own_range
from operators import compose
from sim.ilqr import lqr

clock_spec = importlib.util.spec_from_file_location("frozen_hug_clock", CLOCK)
clock_module = importlib.util.module_from_spec(clock_spec)
clock_spec.loader.exec_module(clock_module)

ARMS = ("bb", "ba", "anchored", "bba")
DT = .25
WHEELBASE = 2.7
MIN_SPEED = .5
MAX_PAIRS = 4
SELECTION_SALT = "h81-bb-first-command-hashed-pairs-v1"
VALIDATION_ATOL = 1e-6


def read(path):
    return json.loads(path.read_bytes())


def write(path, records):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(records, allow_nan=False, sort_keys=True, indent=2) + "\n")
    temp.replace(path)


def digest(payload):
    return sha256(payload).hexdigest()


def wrap(radians):
    return np.arctan2(np.sin(radians), np.cos(radians))


def trace_and_states(receipt):
    case = receipt["case"]
    root = Path(receipt["episode"])
    raw = (root / "factor-plans.jsonl").read_bytes()
    assert digest(raw) == receipt["evidence"]["trace_sha256"]
    payload = (root / "data.pkl").read_bytes()
    assert digest(payload) == read(root / "COMPLETE.json")["data_sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    frames = pickle.loads(payload)[0]["frames"]
    n = len(rows)
    assert n == len(frames) == receipt["frames"]
    assert all((row["step"], row["arm"], row["seed"]) == (t, "bb", case["seed"] + t)
               for t, row in enumerate(rows))
    np.testing.assert_array_equal([row["t_us"] for row in rows], np.arange(n) * 250000)
    np.testing.assert_allclose([frame["time_stamp"] for frame in frames],
                               (np.arange(n) + 1) * DT, rtol=0, atol=1e-9)

    speed = np.array([row["ego_speed"] for row in rows])
    observed_accel = np.array([row["ego_accel"] for row in rows])
    boxes = np.array([frame["ego_box"] for frame in frames])
    scenario = Path(case["scenario"]).read_bytes()
    assert digest(scenario) == case["yaml_sha256"]
    cfg = yaml.safe_load(scenario)
    model_cfg = Path("/mnt/data/hugsim/scenes") / case["dataset"] / str(cfg["scene_name"]) / "cfg.yaml"
    assert "kinematic" not in yaml.safe_load(model_cfg.read_bytes())
    np.testing.assert_allclose(speed[0], cfg["start_velo"], rtol=0, atol=1e-10)
    xy = np.vstack(([cfg["start_ab"][1], -cfg["start_ab"][0]], boxes[:, :2]))
    headings = np.r_[-np.deg2rad(cfg["start_euler"][1]), boxes[:, 6]]
    delta_xy = np.diff(xy, axis=0)[:n-1]
    expected_xy = speed[1:, None] * DT * np.column_stack((np.cos(headings[:n-1]), np.sin(headings[:n-1])))
    np.testing.assert_allclose(delta_xy, expected_xy, rtol=1e-7, atol=1e-7)
    measured_speed = np.linalg.norm(delta_xy, axis=1) / DT
    np.testing.assert_allclose(np.abs(speed[1:]), measured_speed, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(np.diff(speed) / DT, observed_accel[1:], rtol=0, atol=1e-9)
    turn = -wrap(np.diff(headings[:n]))
    steering = np.full(n, np.nan)
    identified = speed[1:] > MIN_SPEED
    steering[0] = float(cfg["start_steer"])
    steering[1:][identified] = np.arctan(turn[identified] * WHEELBASE / (speed[1:][identified] * DT))
    moving_twice = (speed[1:-1] > MIN_SPEED) & (speed[2:] > MIN_SPEED)
    movement_headings = np.arctan2(delta_xy[:, 1], delta_xy[:, 0])
    movement_turn = -wrap(np.diff(movement_headings)[moving_twice])
    movement_steer = np.arctan(movement_turn * WHEELBASE / (measured_speed[:-1][moving_twice] * DT))
    state_steer = steering[1:-1][moving_twice]
    np.testing.assert_allclose(movement_steer, state_steer, rtol=0, atol=1e-7)
    errors = {
        "max_velocity_error_m_s": float(np.max(np.r_[0., np.abs(np.abs(speed[1:]) - measured_speed)])),
        "max_acceleration_error_m_s2": float(np.max(np.r_[0., np.abs(np.diff(speed) / DT - observed_accel[1:])])),
        "max_steer_error_vs_displacement_rad": float(np.max(np.r_[0., np.abs(movement_steer - state_steer)])),
        "steering_displacement_checks": int(len(state_steer)),
    }
    return rows, speed, steering, observed_accel, errors


def eligible_pair_steps(speed, steering):
    steps = []
    for t in range(2, len(speed) - 2):
        if (min(speed[t:t+2]) > MIN_SPEED and
                np.all(np.abs(steering[t:t+2]) < lqr.solver_params.max_steering_angle)):
            steps.append(t)
    return steps


def rank_pair(reconstruction, step):
    return digest(f"{SELECTION_SALT}/{reconstruction}/{step}".encode())


def sources():
    paths = [
        Path(__file__).resolve(), SOURCE / "acceptance.json", SOURCE / "protocol.json",
        HUG / "source-groups.json", FROZEN / "operators.py", CLOCK, WHEEL_CONFIG, CORRECTION,
        TASK / "src/hug/pace/project.py", TASK / "src/hug/controller_replay.py",
        VENDOR / "sim/hugsim_env/envs/hug_sim.py", VENDOR / "sim/ilqr/lqr.py",
        VENDOR / "sim/ilqr/lqr_solver.py", VENDOR / "sim/ilqr/utils.py",
    ]
    return {str(p): digest(p.read_bytes()) for p in paths}


def base_receipts():
    accepted = read(SOURCE / "acceptance.json")
    assert accepted["complete"]
    assert digest((SOURCE / "protocol.json").read_bytes()) == accepted["protocol_sha256"]
    choices = [r for r in accepted["receipts"] if r["case"]["arm"] == "bb"]
    assert len(choices) == len({r["case"]["reconstruction"] for r in choices}) == 81
    return choices


def register():
    config = yaml.safe_load(WHEEL_CONFIG.read_bytes())
    assert config["Lf"] + config["Lr"] == WHEELBASE == lqr.solver_params.wheelbase
    assert DT == config["dt"] and lqr.solver_params.discretization_time == .5
    panels = []
    for receipt in base_receipts():
        rows, speed, steering, _, errors = trace_and_states(receipt)
        case = receipt["case"]
        recon = case["reconstruction"]
        eligible = eligible_pair_steps(speed, steering)
        selected = sorted(eligible, key=lambda t: rank_pair(recon, t))[:MAX_PAIRS]
        dropped = None
        if not eligible:
            dropped = ("insufficient trace" if len(rows) < 5 else
                       "no consecutive pair with two identifiable moving steering states")
        panels.append(dict(reconstruction=recon, scene=case["scenario_id"], domain=case["dataset"],
                           frames=len(rows), eligible_steps=len(eligible), selected_steps=sorted(selected),
                           excluded_reason=dropped, source_episode=receipt["episode"], baseline_state_checks=errors))
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(), sources_sha256=sources(), arms=ARMS,
                    simulator_step_s=DT, solver_step_s=lqr.solver_params.discretization_time,
                    wheelbase_m=WHEELBASE, wall_time_limit_s=None,
                    solver_max_iterations=lqr.solver_params.max_ilqr_iterations,
                    convergence_threshold=lqr.solver_params.convergence_threshold,
                    minimum_speed_m_s_exclusive=MIN_SPEED, pairs_limit_per_reconstruction=MAX_PAIRS,
                    hash_salt=SELECTION_SALT, rows=panels,
                    eligible="Pair t,t+1 has two t>=2 BB states with forward speed >0.5 m/s and identifiable steering. t+2 must exist to recover the recorded acceleration at both decisions. Terminal commands and the first two decisions are excluded.",
                    endpoint="BA matches the original four-second HUGSIM crossing with tangent completion. BBA uses the same normalized pace as the registered own-range transplant.",
                    estimand="Mean absolute difference in counterfactual first commanded acceleration across pair / 0.25 s, first average within reconstruction then across reconstructions. BB, BA, anchored and BBA all reuse the same two saved RL-visited states and simultaneous head outputs.",
                    validation="Reconstruct recorded BB acceleration from the next trace entry and independently from the speed increment. Where identifiable, reconstruct recorded steering-rate from consecutive inferred steering angles. Check the recorded two-component command against the same iterate in the uncapped BB sequence, which contains the wall-clock-capped BB prefixes.")
    path = DEST / "protocol.json"
    if path.exists():
        previous = read(path)
        assert previous == json.loads(json.dumps({**protocol, "created_utc": previous["created_utc"]}))
    else:
        write(path, protocol)
    print("Registered", sum(len(r["selected_steps"]) for r in panels), "pairs across",
          sum(bool(r["selected_steps"]) for r in panels), "reconstructions.", flush=True)


def controls(row, speed, steer):
    il = np.asarray(row["il"], dtype=float)[4:40:5]
    rl = np.asarray(row["rl"], dtype=float)[4:40:5]
    assert il.shape == rl.shape == (8, 3)
    plans = {
        "bb": rl,
        "ba": compose(rl, il),
        "anchored": clock_module.clock_bank(il, rl, [speed, 0., 0.])["anchored"],
        "bba": own_range(rl, il)[0],
    }
    solver_params = replace(lqr.solver_params, max_solve_time=None)
    solver = lqr.ILQRSolver(solver_params=solver_params, warm_start_params=lqr.warm_start_params)
    def iterates(reference, current):
        return [value.input_trajectory[0].tolist() for value in solver.solve(current, reference)]
    answer = {}
    with patch.object(lqr, "plan2control", iterates):
        for arm, plan in plans.items():
            right_forward = np.column_stack((-plan[:, 1], plan[:, 0]))
            if arm == "bb":
                np.testing.assert_array_equal(right_forward, row["submitted"])
            trace = np.asarray(corrected_control(right_forward, {"ego_velo": speed, "ego_steer": steer}))
            assert trace.ndim == 2 and trace.shape[1] == 2 and np.isfinite(trace).all()
            answer[arm] = dict(command=trace[-1].tolist(), iterations=len(trace))
            if arm == "bb":
                answer[arm]["uncapped_trace"] = trace
    return answer


def match_bb(iterates, acceleration, steering_now, steering_next):
    steer_rate = (steering_next - steering_now) / DT
    use_steer = bool(np.isfinite(steer_rate))
    observed = np.array([acceleration, steer_rate]) if use_steer else np.array([acceleration])
    errors = np.max(np.abs(iterates[:, :len(observed)] - observed), axis=1)
    closest = int(np.argmin(errors))
    return dict(observed_acceleration_m_s2=float(acceleration),
                observed_steering_rate_rad_s=float(steer_rate) if use_steer else None,
                closest_iterate=closest, closest_max_error_si=float(errors[closest]),
                matched_observed_components=len(observed))


def replay(job):
    receipt, steps = job
    rows, speed, steering, recorded_accel, _ = trace_and_states(receipt)
    ticks = {}
    for t in sorted({t for pair in steps for t in (pair, pair+1)}):
        actions = controls(rows[t], speed[t], steering[t])
        check = match_bb(actions["bb"].pop("uncapped_trace"), recorded_accel[t+1], steering[t], steering[t+1])
        ticks[t] = dict(step=t, input_sha256=rows[t]["input_sha256"], head_noise_sha256=rows[t]["noise_sha256"],
                        measured_forward_speed_m_s=float(speed[t]), inferred_steer_rad=float(steering[t]),
                        controls=actions, bb_recorded_action_check=check)
    for t in steps:
        start, end = ticks[t], ticks[t+1]
        changes = {arm: float((end["controls"][arm]["command"][0] -
                               start["controls"][arm]["command"][0]) / DT) for arm in ARMS}
        yield dict(reconstruction=receipt["case"]["reconstruction"], scene=receipt["case"]["scenario_id"],
                   domain=receipt["case"]["dataset"], first_step=t, first=start, next=end,
                   command_acceleration_change_m_s3=changes)


def replay_job(job):
    return list(replay(job))


def assess(protocol, raw, elapsed):
    source_groups = read(HUG / "source-groups.json")["rows"]
    reconstructions = defaultdict(list)
    diagnostics = {}
    for row in raw:
        recon = row["reconstruction"]
        reconstructions[recon].append({k: abs(v) for k, v in row["command_acceleration_change_m_s3"].items()})
        for tick in (row["first"], row["next"]):
            identity = recon, tick["step"]
            diagnostics[identity] = tick["bb_recorded_action_check"]
    vals = pd.DataFrame({recon: pd.DataFrame(pairs).mean() for recon, pairs in reconstructions.items()}).T.sort_index()
    for arm in ARMS[1:]:
        vals[f"{arm}_minus_bb"] = vals[arm] - vals["bb"]
    check_rows = list(diagnostics.values())
    matched = sum(r["closest_max_error_si"] <= VALIDATION_ATOL for r in check_rows)
    both_matched = sum(r["matched_observed_components"] == 2 and r["closest_max_error_si"] <= VALIDATION_ATOL
                       for r in check_rows)
    both_tested = sum(r["matched_observed_components"] == 2 for r in check_rows)
    validation = dict(total=len(check_rows), matched=matched, two_components_tested=both_tested,
                      two_components_matched=both_matched,
                      max_error_si=max(r["closest_max_error_si"] for r in check_rows),
                      atol_si=VALIDATION_ATOL)
    return dict(validated=matched == len(check_rows), validation=validation,
                protocol_sha256=digest((DEST / "protocol.json").read_bytes()),
                pairs=len(raw), reconstructions=len(vals), domain_counts=dict(Counter(r["domain"] for r in protocol["rows"]
                                                         if r["reconstruction"] in vals.index)),
                known_source_groups=len({source_groups[k]["source_group"] for k in vals.index}),
                bootstrap_reconstruction=summarize(vals, vals.index, draws=5000),
                bootstrap_source=summarize(vals, [source_groups[k]["source_group"] for k in vals.index], draws=5000),
                bootstrap_method="5000 paired percentile replicates, reconstruction-weighted mean",
                units="m/s^3 for absolute differences of first acceleration commands over 0.25 s",
                elapsed_seconds=elapsed)


def run(pilot, workers):
    protocol = read(DEST / "protocol.json")
    assert sources() == protocol["sources_sha256"]
    all_receipts = {r["case"]["reconstruction"]: r for r in base_receipts()}
    eligible = [r for r in protocol["rows"] if r["selected_steps"]]
    if pilot:
        domains = sorted({r["domain"] for r in eligible})
        eligible = [next(r for r in eligible if r["domain"] == d) for d in domains]
    jobs = [(all_receipts[r["reconstruction"]], r["selected_steps"][:1] if pilot else r["selected_steps"])
            for r in eligible]
    start = monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        raw = [r for scene in pool.map(replay_job, jobs) for r in scene]
    assert len(raw) == sum(len(steps) for _, steps in jobs)
    summary = assess(protocol, raw, monotonic() - start)
    name = "pilot" if pilot else "acceptance"
    if not pilot:
        summary["status"] = "accepted" if summary["validated"] else "state_validation_failed"
        target = DEST / "pairs.jsonl"
        payload = "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in raw)
        temp = target.with_suffix(".tmp")
        temp.write_text(payload)
        temp.replace(target)
        summary["pairs_sha256"] = digest(target.read_bytes())
    write(DEST / (name + ".json"), summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "pilot", "run"))
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    if options.stage == "register":
        register()
    else:
        run(options.stage == "pilot", options.workers)


if __name__ == "__main__":
    main()
