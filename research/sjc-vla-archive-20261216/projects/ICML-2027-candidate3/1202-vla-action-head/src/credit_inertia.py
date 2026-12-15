"""Causal World4Scorer-style EC re-ranking on the frozen VLA's actual K64 menu."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from tracking_geometry import activate_runtime, load_vocabulary


TASK = Path(__file__).resolve().parents[1]
CACHE = TASK / "cache/credit_inertia"
EVIDENCE = TASK / "evidence/credit_inertia"
SOURCE = TASK / "cache/policy-credit-v1"
PLAN = SOURCE / "panel.json"
SPECS = TASK / "configs/spatial_vlm-formal-v1/policy-specs.json"
DATA = TASK.parents[1] / "ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json"
DEV = TASK / "evidence/native/tune-panels/dev.json"
WIDTH = 64
DT = 0.1
GRID = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 1.0)
MODES = ("online-memory", "history-ctra", "history-previous-vla")
FEATURES = ("acceleration", "jerk", "yaw_rate", "yaw_accel")
BAD_EC_LOG = np.log(0.01)


def identity(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending.json")
    if path.is_file() and read(path) != payload:
        raise RuntimeError(f"Frozen receipt changed at {path}")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


@lru_cache(maxsize=2)
def raw_log(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


@dataclass(frozen=True)
class EgoObservation:
    token: str
    recording: str
    log: str
    clock_us: int
    translation: tuple
    quaternion: tuple
    dynamics: tuple


def observation(frame, recording):
    """Project a sensor tick to the ego-only interface before invoking the policy."""
    return EgoObservation(
        frame["token"], recording, frame["log_name"], int(frame["timestamp"]),
        tuple(frame["ego2global_translation"][:2]), tuple(frame["ego2global_rotation"]),
        tuple(frame["ego_dynamic_state"]),
    )


def visible_history(row):
    frames = raw_log(row["raw_path"])
    index = row["frame_index"]
    history = frames[index - 3:index + 1]
    if len(history) != 4 or history[-1]["token"] != row["token"]:
        raise ValueError(f"Observation identity differs at {row['token']}")
    result = [observation(frame, row["session"]) for frame in history]
    if any(frame.log != row["log_name"] for frame in result):
        raise ValueError(f"Visible observation history crosses a log at {row['token']}")
    return result


def shift(old, current):
    elapsed = (current.clock_us - old.clock_us) * 1e-6
    if (old.recording, old.log) != (current.recording, current.log) or not 0 < elapsed <= 0.55:
        return 0
    amount = round(elapsed / DT)
    return amount if 1 <= amount <= 5 else 0


class Tracker:
    """Official LQR+bicycle and EC, initialized from only visible ego measurements."""

    def __init__(self):
        activate_runtime("v2.2", CACHE / "runtime")
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics

        self.vehicle = get_pacifica_parameters()
        self.sampling = TrajectorySampling(num_poses=40, interval_length=DT)
        self.simulator = PDMSimulator(self.sampling)
        self.comfort = pdm_comfort_metrics
        self.vocabulary = load_vocabulary().astype(np.float64)

    def ego_state(self, obs):
        from pyquaternion import Quaternion
        from navsim.common.dataclasses import EgoStatus
        from navsim.planning.scenario_builder.navsim_scenario_utils import ego_status_to_ego_state
        from nuplan.common.actor_state.state_representation import TimePoint

        yaw = Quaternion(*obs.quaternion).yaw_pitch_roll[0]
        dynamic = np.asarray(obs.dynamics, dtype=np.float32)
        body = EgoStatus(np.array((*obs.translation, yaw), dtype=np.float64), dynamic[:2], dynamic[2:],
                         np.zeros(4, dtype=np.float32), True)
        return ego_status_to_ego_state(body, self.vehicle, TimePoint(obs.clock_us))

    def run(self, obs, paths):
        from navsim.common.dataclasses import Trajectory
        from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory

        ego = self.ego_state(obs)
        proposals = [transform_trajectory(Trajectory(path, self.sampling), ego) for path in paths]
        samples = np.stack([get_trajectory_as_array(path, self.sampling, ego.time_point) for path in proposals])
        result = self.simulator.simulate_proposals(samples, ego)
        if result.shape != (len(paths), 41, 11) or not np.isfinite(result).all():
            raise ValueError(f"Invalid official LQR output at {obs.token}")
        return result

    def comfort_matrix(self, previous, current, amount):
        """Rows are previous commands and columns are current commands."""
        if not 1 <= amount <= 5:
            raise ValueError("EC overlap is unavailable without an adjacent observed tick")
        previous, current = previous[:, amount:], current[:, :-amount]
        clock = np.arange(current.shape[1]) * DT
        a = self.comfort.extract_features(previous, clock)
        b = self.comfort.extract_features(current, clock)
        pass_field = []
        for field in FEATURES:
            distance = b[field][None] - a[field][:, None]
            rms = self.comfort.calculate_rms(distance.reshape(-1, len(clock)))
            pass_field.append(rms.reshape(len(previous), len(current)) <= getattr(self.comfort, f"{field}_threshold"))
        return np.logical_and.reduce(pass_field)


def ctra_reference(history):
    """Physical counterplan committed at the previous observed tick."""
    from pyquaternion import Quaternion

    # Current measurement is used only as the start state for current candidates.
    earlier, previous = history[-3:-1]
    yaw = [Quaternion(*obs.quaternion).yaw_pitch_roll[0] for obs in (earlier, previous)]
    phase = yaw[1] - yaw[0]
    delta = (previous.clock_us - earlier.clock_us) * 1e-6
    rate = float(np.clip(np.arctan2(np.sin(phase), np.cos(phase)) / max(delta, DT), -0.4, 0.4))
    vx, _, ax, _ = previous.dynamics
    # Bound constant acceleration and smoothly stop longitudinal motion at zero.
    # Applying the same bound across policies prevents growth from a single noisy tick.
    t = np.arange(1, 41, dtype=np.float64) * DT
    speed = np.maximum(0.0, vx + np.clip(ax, -3.0, 2.0) * (t - DT / 2))
    lateral_heading = (t - DT / 2) * rate
    heading = t * rate
    return np.stack((np.cumsum(speed * np.cos(lateral_heading) * DT),
                     np.cumsum(speed * np.sin(lateral_heading) * DT), heading), axis=-1)


def choose(scores, compatible, beta):
    if compatible is None or beta == 0:
        return int(np.argmax(scores))
    return int(np.argmax(scores.astype(np.float64) + (beta * BAD_EC_LOG) * ~compatible))


def metadata(split):
    source = read(DATA)
    base_split = split.split("-")[0]
    if base_split not in ("TRAIN", "TUNE"):
        raise ValueError("Only authorized TRAIN and frozen TUNE scopes are registered")
    return {source["rows"][i]["token"]: source["rows"][i] for i in source["indices"][base_split]}


def load_menu(folder, fixture=False):
    proof = read(folder / "PASS.json")
    menu = folder / "menu.npz"
    if proof["status"] != "PASS" or proof["contains_outcomes"] or proof["menu_sha256"] != identity(menu):
        raise ValueError("The original policy menu failed its observation-only receipt")
    with np.load(menu, allow_pickle=False) as payload:
        arrays = {key: payload[key] for key in ("token", "ids", "base", "chosen", "indices")}
    count = len(arrays["token"])
    if (arrays["base"].shape != (count, WIDTH) or arrays["ids"].shape != (count, WIDTH) or
            (np.diff(np.sort(arrays["ids"], axis=1), axis=1) <= 0).any() or not np.isfinite(arrays["base"]).all() or
            (arrays["ids"] < 0).any() or (arrays["ids"] >= 8192).any() or len(set(arrays["token"])) != count):
        raise ValueError("K64 actions or model scores do not meet the frozen policy contract")
    reconstructed = arrays["ids"][np.arange(count), arrays["base"].argmax(axis=1)]
    np.testing.assert_array_equal(arrays["chosen"], reconstructed)
    spec = read(SPECS)
    expected = next(s for s in spec["policies"] if s["name"] == "spatial_vlm-projected-ensemble")
    registered = read(PLAN)
    if registered["model"] != expected or registered["frozen_specs"] != identity(SPECS) or expected["budget"] != WIDTH:
        raise ValueError("The source menu does not match the sealed K64 policy")
    if fixture and count != 16:
        raise ValueError("The true TRAIN fixture must contain exactly the approved sixteen rows")
    return arrays


def feedback(version, menu, fixture):
    where = SOURCE / ("native-fixture" if fixture else "native") / version
    proof = read(where / "PASS.json")
    packed = where / "feedback.npz"
    if proof["status"] != "PASS" or proof["sha256"] != identity(packed) or proof["rows"] != len(menu["token"]):
        raise ValueError("Unverified native TRAIN label panel")
    with np.load(packed, allow_pickle=False) as value:
        for key in ("ids", "token"):
            np.testing.assert_array_equal(value[key], menu[key])
        return {key: value[key] for key in ("metrics", "clock", "edges", "bits", "fields")}


def audit(fixture, limit):
    sys.path.insert(0, str(TASK / "src/native"))
    import score
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array

    observed = metadata("TRAIN")
    menu = load_menu(SOURCE / ("fixture" if fixture else "TRAIN"), fixture)
    outcomes = feedback("v2.2", menu, fixture)
    action = Tracker()
    score.initialize("v2.2", "TRAIN", DT, CACHE / "audit-runtime")
    paths, _, _ = score.population("TRAIN", "v2.2")
    starts = outcomes["edges"]
    if not fixture and limit < len(starts):
        starts = starts[np.random.default_rng(20261202).choice(len(starts), limit, replace=False)]
    lookup = {tuple(edge): i for i, edge in enumerate(outcomes["edges"])}
    worst_ego_error = 0.0
    worst_tracker_error = 0.0
    for prev, cur in starts:
        states = []
        tick = []
        for i in (prev, cur):
            token = str(menu["token"][i]); obs = visible_history(observed[token])[-1]
            log, path = paths[token]
            metric_cache = score.load_cache(path)
            score.verify_cache_identity(metric_cache, "v2.2", log, token)
            if (obs.clock_us != metric_cache.timepoint.time_us or obs.clock_us != outcomes["clock"][i] or
                    metric_cache.ego_state.tire_steering_angle != 0.0):
                raise ValueError("Visible clock or native zero-steering convention differs")
            old = ego_state_to_state_array(metric_cache.ego_state)
            new = ego_state_to_state_array(action.ego_state(obs))
            worst_ego_error = max(worst_ego_error, float(np.abs(old - new).max()))
            np.testing.assert_allclose(old, new, rtol=0, atol=1e-12)
            current = action.run(obs, action.vocabulary[menu["ids"][i]])
            chosen = int((i * 43 + 7) % WIDTH)
            independent = score.score_plan(metric_cache, action.vocabulary[menu["ids"][i, chosen]],
                                           "v2.2", "TRAIN", log, token)
            reference = independent["ego_simulated_states"]
            worst_tracker_error = max(worst_tracker_error, float(np.abs(current[chosen] - reference).max()))
            np.testing.assert_allclose(current[chosen], reference, rtol=0, atol=1e-9)
            states.append(current)
            tick.append(obs)
        matched = action.comfort_matrix(*states, shift(*tick))
        frozen = np.unpackbits(outcomes["bits"][lookup[(prev, cur)]], count=WIDTH**2).reshape(WIDTH, WIDTH)
        np.testing.assert_array_equal(matched, frozen)
    stats = {"status": "PASS", "split": "TRAIN", "fixture": fixture, "pairs": len(starts),
             "visible_initial_state_max_abs": worst_ego_error, "independent_tracker_max_abs": worst_tracker_error,
             "native_ec_bit_mismatches": 0, "native_ec_cells": len(starts) * WIDTH**2}
    publish(EVIDENCE / ("fixture-parity.json" if fixture else f"train-parity-{limit}.json"), stats)
    print(json.dumps(stats), flush=True)


def replay_train(fixture):
    """Quantify the original online recurrence with only the TRAIN geometry oracle."""
    from recourse_native import score_with_comfort

    menu = load_menu(SOURCE / ("fixture" if fixture else "TRAIN"), fixture)
    v1 = feedback("v1.1", menu, fixture)
    v2 = feedback("v2.2", menu, fixture)
    rows = read(PLAN)["rows"]
    tokens = menu["token"].tolist()
    if tokens != [row["token"] for row in rows[:len(tokens)]]:
        raise ValueError("The K64 roster is not the recorded TRAIN panel")
    limits = dict(zip(v2["edges"][:, 1], range(len(v2["edges"])), strict=True))
    if len(limits) != len(v2["edges"]) or np.any(np.diff(v2["edges"][:, 1]) <= 0):
        raise ValueError("TRAIN must provide unique chronological edges")
    part = np.asarray([row["part"] for row in rows[:len(tokens)]])
    trivial = menu["base"].argmax(1)
    result = {}
    for beta in GRID:
        picked = trivial.copy()
        valid_ec = np.full(len(tokens), np.nan)
        for cur, j in limits.items():
            prev, target = v2["edges"][j]
            if (cur != target or prev >= cur or rows[prev]["block"] != rows[cur]["block"] or
                    rows[prev]["log"] != rows[cur]["log"]):
                raise ValueError("An unapproved TRAIN edge entered online recurrence")
            row = np.unpackbits(v2["bits"][j, picked[prev] * 8:(picked[prev] + 1) * 8]).astype(bool)
            picked[cur] = choose(menu["base"][cur], row, beta)
            valid_ec[cur] = row[picked[cur]]
        ids = np.arange(len(tokens))
        m1, m2 = v1["metrics"][ids, picked], v2["metrics"][ids, picked]
        e = score_with_comfort(m2, valid_ec)
        result[str(beta)] = {str(k): {
            "rows": int(mask.sum()), "valid_ec_rows": int(np.isfinite(valid_ec[mask]).sum()),
            "ec": float(np.nanmean(valid_ec[mask])) if np.isfinite(valid_ec[mask]).any() else None,
            "pdms": float(m1[mask, -1].mean()), "epdms": float(e[mask].mean()), "noec": float(m2[mask, -1].mean()),
            "changed": float(np.mean(picked[mask] != trivial[mask])),
        } for k in np.unique(part) if (mask := part == k).any()}
    name = "fixture-online-replay.json" if fixture else "train-online-replay.json"
    publish(EVIDENCE / name, {"status": "PASS", "metrics": result, "source": str(PLAN), "scope": "TRAIN"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("audit", "train-replay"))
    cli.add_argument("--fixture", action="store_true")
    cli.add_argument("--limit", type=int, default=24)
    args = cli.parse_args()
    if not 1 <= args.limit <= 128:
        cli.error("Use a TRAIN audit of at most 128 adjacent pairs")
    activate_runtime("v2.2", CACHE / "runtime")
    if args.phase == "audit":
        audit(args.fixture, args.limit)
    else:
        replay_train(args.fixture)
