"""Register and calibrate a strictly past-box-only target pose prior."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

import natural_actor_transfer as actor
from natural_risk_panel import frames_for, tracks
from qwen_cohort import PILOT, digest, drive_id, read, write_local
from world_view_inputs import require


OUT = PILOT / "results/natural-observed-prior"
CONFIRM = PILOT / "results/natural-risk-panel-confirm64"
CONFIRM_INPUT = CONFIRM / "inputs.json"
OLD_INPUT = actor.INPUT
PROTOCOL = OUT / "protocol.json"
CALIBRATION = OUT / "calibration.json"
NOTE = PILOT / "notes/natural-observed-prior.md"
SOURCE = (actor.INPUT, PILOT / "inputs/qwen-navtest-lockbox.json", PILOT / "results/navsim-native-bank/tune-inputs.json")
MODELS = ("A", "B")
ALPHA = .05
MIN_LAG_US, MAX_LAG_US = 500_000, 1_525_000
SCALE = np.array([.75, .45, .40, .25, .15])
BINS = (6, 6, 2, 2, 6)
T = actor.TIMES
FUTURE_SCALE = np.column_stack((.50*T + .30*T**2, .40*T + .25*T**2, .10*T + .05*T**2))


def session(c):
    return drive_id(c["query"]["log_name"])


def read_roster(path):
    return read(path)["cases"]


def register():
    old = read_roster(OLD_INPUT)
    groups = {session(c) for c in old}
    require(len(old) == len(groups) == 96, "Use one prior geometry residual row per old complete drive")
    actor.check_protocol()
    actor.freeze(PROTOCOL, {
        "schema": 1, "risk_selection_sources_sha256": actor.bind(SOURCE),
        "scenario_source": "96 previously published risk-panel drives as geometry-only development calibration",
        "parent_evaluation_core": digest(actor.PROTO), "calibration_session_count": len(groups),
        "confirmation_input": str(CONFIRM_INPUT), "history_actual_lag_us": [MIN_LAG_US, MAX_LAG_US],
        "public_history_fields": ["target_track_identity", "past_box_xy_length_width_yaw", "past_ego_SE2", "past_timestamp_us", "current_ego_SE2"],
        "private_fields": ["current_actor_box", "absolute_future_actor_box", "nineteen confirmation contact labels"],
        "B_additional": ["future_relative_xy_to_actor_t0", "future_relative_yaw_to_actor_t0", "future_presence"],
        "initial_coordinates_xy_lwyaw_scale": SCALE.tolist(), "dynamic_coordinates_dxdy_yaw_scale": FUTURE_SCALE.tolist(),
        "bins_xy_lwyaw": list(BINS), "family_alpha": ALPHA, "rank": "ceil(0.95*(n+1)); per-calibration-drive maximum standardized observed discrepancy",
        "A_absence_rule": "A assumes persistence. The applied score calibrates on actually available ticks. Its persistence failures are explicitly outside the validation support.",
        "active_budget": [0, 4], "confirmation_menu": [7, 12, 4],
        "nominal_physical_point_baseline": "Constant velocity historical pose/size point forecast, no queries",
    })


def check_protocol():
    actor.check_protocol()
    p = read(PROTOCOL)
    require(all(digest(Path(file)) == h for file, h in p["risk_selection_sources_sha256"].items()) and p["parent_evaluation_core"] == digest(actor.PROTO)
            and p["bins_xy_lwyaw"] == list(BINS) and p["family_alpha"] == ALPHA, "A frozen data partition or prior protocol changed")


def bound_confirmation():
    data = read_roster(CONFIRM_INPUT)
    forbidden = {session(c) for f in SOURCE for c in read_roster(f)}
    groups = Counter(session(c) for c in data)
    lock = read(CONFIRM / "drive-lock.json")
    # The confirmation design may transparently fall short of a risk quota or use repeated states in a drive.
    require(len(data) == len({c["query"]["token"] for c in data}) <= 64 and not (set(groups) & forbidden)
            and groups and max(groups.values()) <= 3
            and all(c["query"]["splits"] == ["TRAIN"] for c in data), "A confirmation drive overlaps or a roster quota changed")
    require(lock["manifest_sha256"] == digest(CONFIRM_INPUT) and set(groups) == set(lock["full_eval_drives"])
            and not lock["official_or_future_labels_opened"], "Confirmation roster and pre-input drive lock disagree")
    return data


def native_pose(frame):
    from pyquaternion import Quaternion

    # NAVSIM _build_ego_status uses this yaw convention for tilted quaternions.
    return np.asarray(frame["ego2global_translation"][:2], dtype=np.float64), Quaternion(*frame["ego2global_rotation"]).yaw_pitch_roll[0]


def historical_prior(case):
    query = case["query"]
    token = case["screening_target"]["track_token"]
    j = query["frame_index"]
    frames = frames_for(query["raw_path"])
    current = frames[j]
    # Never call `tracks` on this current frame. Only the ego transform and time/identity are read.
    require(current["token"] == query["token"] and j >= 3, "Raw history identity mismatch")
    ego_xy, ego_yaw = native_pose(current)
    now = int(current["timestamp"])
    r = actor.rotation(ego_yaw)
    ages, centers, reasons, sizes, yaws = [], [], [], [], []
    for frame in frames[j-3:j]:
        lag = now - int(frame["timestamp"])
        if not MIN_LAG_US <= lag <= MAX_LAG_US:
            reasons.append({"token": frame["token"], "age_us": lag, "status": "outside_causal_lag"})
            continue
        past_box = tracks(frame).get(token)
        if past_box is None:
            reasons.append({"token": frame["token"], "age_us": lag, "status": "target_not_in_past_boxes"})
            continue
        _, box = past_box
        old_xy, old_yaw = native_pose(frame)
        centers.append((old_xy - ego_xy) @ r + box[:2] @ actor.rotation(old_yaw - ego_yaw).T)
        ages.append(-lag / 1e6)
        sizes.append(box[3:5].tolist())
        yaws.append(float(actor.wrap(box[6] + old_yaw - ego_yaw)))
        reasons.append({"token": frame["token"], "age_us": lag, "status": "past_box_used"})
    if not ages:
        return None, reasons
    a = np.asarray(ages)
    xy = np.stack(centers)
    if len(a) == 1:
        pos, velocity = xy[0], np.zeros(2)
    else:
        pos, velocity = np.linalg.lstsq(np.column_stack((np.ones(len(a)), a)), xy, rcond=None)[0]
    prediction = np.r_[pos, np.median(np.asarray(sizes), axis=0), yaws[-1]]
    require(np.isfinite(prediction).all() and np.isfinite(velocity).all(), "Past-based estimator returned invalid values")
    return {"phase_xy_lwyaw": prediction, "velocity": velocity, "past_count": len(a), "current_ego_pose": np.r_[ego_xy, ego_yaw]}, reasons


def private_target(prior, target):
    _, centers, yaw, exists, dims, initial = target
    ego = prior["current_ego_pose"]
    require(np.linalg.norm(ego[:2] - initial[:2]) < 1e-5 and abs(float(actor.wrap(ego[2] - initial[2]))) < 1e-7,
            "Raw ego frame differs from official footprint anchor")
    q = actor.rotation(ego[2])
    pos0 = (centers[0] - ego[:2]) @ q
    true_yaw0 = float(actor.wrap(yaw[0] - ego[2]))
    true = np.r_[pos0, dims, true_yaw0]
    relatives = np.zeros((len(T), 2))
    yaw_difference = np.zeros(len(T))
    relatives[exists] = (centers[exists] - centers[0]) @ q
    yaw_difference[exists] = actor.wrap(yaw[exists] - yaw[0])
    require(np.array_equal(relatives[0], np.zeros(2)) and yaw_difference[0] == 0.0, "Current absolute phase leaked into relative script")
    return true, relatives, yaw_difference, exists


def residuals(prior, true):
    initial, rel, yaw, exists = true
    e = initial - prior["phase_xy_lwyaw"]
    e[4] = actor.wrap(e[4])
    dynamics = np.column_stack((rel - T[:, None] * prior["velocity"], actor.wrap(yaw)))
    observed = exists & (T > 0)
    normalized = np.max(abs(e) / SCALE)
    total = max(normalized, np.max(abs(dynamics[observed]) / FUTURE_SCALE[observed])) if observed.any() else normalized
    return {"current_error_xy_lwyaw": e.tolist(), "maximum_future_error_xyyaw": np.max(abs(dynamics[observed]), axis=0).tolist() if observed.any() else [0.0] * 3,
            "A": float(total), "B": float(normalized), "all_steps_present": bool(exists.all()), "observed_steps": int(exists.sum())}


def calibration():
    check_protocol()
    if CALIBRATION.exists():
        previous = read(CALIBRATION)
        require(previous["protocol_sha256"] == digest(PROTOCOL) and previous["calibration_input_sha256"] == digest(OLD_INPUT),
                "Calibration is already committed for different inputs")
        return
    engine = actor.Official()
    cases = read_roster(OLD_INPUT)
    accepted, skipped = [], []
    started = perf_counter()
    for j, c in enumerate(cases, 1):
        p, evidence = historical_prior(c)
        t, audit = actor.target_geometry(c, engine.load(c))
        base = {"token": c["query"]["token"], "session": session(c), "risk_class": c["risk_class"], "history_slots": evidence}
        if p is None or t is None:
            skipped.append({**base, "target_mapping": audit, "past_box_missing": p is None})
        else:
            accepted.append({**base, **residuals(p, private_target(p, t)), "past_count": p["past_count"]})
        if j % 12 == 0:
            print(f"Geometry calibration {j}/{len(cases)}", flush=True)
    n = len(accepted)
    rank = int(np.ceil((1.0 - ALPHA) * (n + 1)))
    require(n >= rank and len({r["session"] for r in accepted}) == n, "95% score is not finite for this unique-drive calibration")
    q = {m: float(np.sort([r[m] for r in accepted])[rank - 1]) for m in MODELS}
    write_local(CALIBRATION, {"protocol_sha256": digest(PROTOCOL), "calibration_input_sha256": digest(OLD_INPUT),
        "coverage_target": 1-ALPHA, "rank": rank, "calibration_drives": n, "radius_multiplier": q,
        "current_radius": {m: (q[m]*SCALE).tolist() for m in MODELS}, "A_final_relative_radius": (q['A']*FUTURE_SCALE[-1]).tolist(),
        "elapsed_s": perf_counter()-started, "rows": accepted, "missing": skipped})
    print(f"Geometry calibration locked {n} drives at rank {rank}: {q}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "calibrate"))
    args = parser.parse_args()
    {"register": register, "calibrate": calibration}[args.stage]()


if __name__ == "__main__":
    main()
