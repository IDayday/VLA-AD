"""Audit retrospective HUGSIM plan labels against physically executed futures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from build_candidate_bank import PILOT, fingerprint, read_json, require, sha256, write_json, write_npz
from hugsim_feedback import ACCEPTED, OUTPUT as SOURCE_BANK


OUTPUT = PILOT / "results/hugsim-replanning"
VENDOR = Path("/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/vendor/"
              "HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e/sim")
SIMULATOR = Path("/mnt/workspace/Alpamayo/1121-first-baselines/code/hugsim/simulator.py")
REFERENCES = (
    VENDOR / "utils/score_calculator.py", VENDOR / "utils/sim_utils.py",
    VENDOR / "hugsim_env/envs/hug_sim.py", SIMULATOR,
)
STEP_SECONDS = 0.25
PLAN_SECONDS = np.arange(1, 9) * 0.5
EVENT_SECONDS = np.asarray([0.5, 1, 2, 4])
EVENT_TICKS = (EVENT_SECONDS / STEP_SECONDS).astype(int)
ANCHORS = {"input": 0, "input_minus_step": -1, "score_post_step": 1}
SCORES = ("nc", "dac", "ttc", "c", "pdms")
BOOTSTRAP_SEED = 20261201
BOOTSTRAP_REPS = 4000
STRATA = ("nc0_no_collision", "nc0_collision", "nc1_no_collision", "nc1_collision")
ERROR_THRESHOLD = (1.0, 2.0)
HALF_SECOND = 2
INPUT_TO_SCORE_HORIZON = 1 + 7 * HALF_SECOND
TERM = ("contact", "goal", "off_route", "truncated", "step_limit")


def lock_protocol(output):
    protocol = {
        "source_bank": fingerprint(SOURCE_BANK / "first_inputs.npz"),
        "source_index": fingerprint(ACCEPTED),
        "evaluation_code": fingerprint(Path(__file__).resolve()),
        "official_references": [fingerprint(path) for path in REFERENCES],
        "step_s": STEP_SECONDS, "native_plan_s": PLAN_SECONDS.tolist(),
        "official_score_s": [0, *PLAN_SECONDS[:7].tolist()],
        "event_s": EVENT_SECONDS.tolist(), "event_anchor_offset_in_steps": ANCHORS,
        "event_starts_after_anchor": True,
        "complete_window_s": 4, "score_actor_window_s": 3.5,
        "complete_event": ["full horizon", "physical contact", "noncontact goal terminal"],
        "primary_frame_set": "4 seconds of input-anchored follow-up or an observed contact/goal",
        "right_censor": ["noncontact off-route terminal", "truncation", "400-decision cap"],
        "known_negative_goal_terminal": "absorbing within the observed episode",
        "zero_lead": "input action transitions into physical contact at score timestamp",
        "alerts": {"nc": "==0", "dac": "<1", "ttc": "==0", "comfort": "==0",
                   "nc_or_ttc": "(nc==0)|(ttc==0)"},
        "prefix_comparison_s": STEP_SECONDS, "next_plan_alignment": "same absolute timestamps",
        "deviation_threshold_m": ERROR_THRESHOLD, "primary_deviation": "input-anchored local trajectory",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPS, "unit": "base reconstruction"},
    }
    path = output / "protocol.json"
    require(not path.exists() or read_json(path) == json.loads(json.dumps(protocol)), f"Protocol already locked: {path}")
    if not path.exists():
        write_json(path, protocol)
    print(f"Locked analysis protocol at {path}", flush=True)


def check_protocol(output):
    path = output / "protocol.json"
    protocol = read_json(path)
    datapoints = [protocol["source_bank"], protocol["source_index"], protocol["evaluation_code"],
                  *protocol["official_references"]]
    for item in datapoints:
        require(sha256(Path(item["path"])) == item["sha256"], f"Locked source changed: {item['path']}")
    return sha256(path)


def world_xy(local, ego_box):
    """Reconstruct world XY with complex rotation independent of upstream implementation."""
    local_c = local[..., 0] + 1j * local[..., 1]
    global_c = local_c * np.exp(1j * ego_box[..., None, 6]) + (
        ego_box[..., None, 0] + 1j * ego_box[..., None, 1]
    )
    return np.stack([global_c.real, global_c.imag], axis=-1)


def interpolate_native(native, seconds):
    positions = seconds * 10
    floor = np.floor(positions).astype(np.int32)
    alpha = positions - floor
    with_zero = np.concatenate((np.zeros_like(native[:, :1]), native), axis=1)
    return (1 - alpha[:, None]) * with_zero[:, floor] + alpha[:, None] * with_zero[:, floor + 1]


def observed_points(states, ticks):
    last = len(states) - 1
    valid = (ticks >= 0) & (ticks <= last)
    return np.where(valid[..., None], states[np.clip(ticks, 0, last)], np.nan)


def outcome_windows(actions, collision_tick, terminal_type, n_steps):
    starts = actions[:, None, None] + np.asarray(list(ANCHORS.values()))[None, :, None]
    ends = starts + EVENT_TICKS
    eligible = (starts >= 0) & (starts < n_steps) & (starts < collision_tick)
    positive = eligible & (collision_tick <= ends)
    negative = eligible & ~positive & ((ends <= n_steps) | (terminal_type == "goal"))
    return np.where(positive, 1, np.where(negative, 0, -1)).astype(np.int8)


def terminal_type(receipt, n, physical, rc):
    end = receipt["terminal"]
    require(end["collision"] == bool(physical[-1]) and abs(rc[-1] - end["route_completion"]) < 1e-9,
            "Terminal state differs from physical frame")
    require(not np.any(physical[:-1]), "Collision before the last frame of a terminating simulator")
    if physical[-1]:
        require(end["terminated"], "Physical collision did not terminate")
        return "contact"
    if end["terminated"]:
        return "goal" if rc[-1] >= 1.0 else "off_route"
    if end["truncated"]:
        return "truncated"
    require(n == 400, "Nonterminal episode ended before the 400 step limit")
    return "step_limit"


@dataclass(frozen=True)
class Job:
    scenario: str
    reconstruction: str
    episode: Path
    digest: str


def jobs():
    source = read_json(ACCEPTED)
    by_path = {Path(row["episode"]): row for row in source}
    require(len(by_path) == 2616, "Duplicate or missing accepted episodes")
    with np.load(SOURCE_BANK / "first_inputs.npz", allow_pickle=False) as inputs:
        episodes = inputs["episode"]
        scene_names = inputs["scenario"]
        reconstructions = inputs["reconstruction"]
    cases = []
    for i, episode_name in enumerate(episodes.reshape(-1)):
        path = Path(episode_name)
        index = by_path.pop(path)
        scene_index = i // 6
        scenario = str(scene_names[scene_index])
        require(index["case"]["scenario_id"] == scenario, f"Different accepted identity: {path}")
        cases.append(Job(scenario, str(reconstructions[scene_index]), path, index["evidence"]["inference_sha256"]))
    require(not by_path, "Unconsumed accepted episodes")
    return cases


def verified_data(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"Official digest mismatch: {path}")
    return data


def read_trace(path, n, digest):
    hash_trace = hashlib.sha256()
    local, encoded_xy, boxes, times = [], [], [], []
    with path.open("rb") as stream:
        for i, line in enumerate(stream):
            hash_trace.update(line)
            row = json.loads(line)
            raw_time = row["timestamp_us"]
            observed = row["input"]["ego_observation"]
            require(row["decision_step"] == i and raw_time == i * 250_000
                    and observed["timestamp"] == i * STEP_SECONDS
                    and row["source_hz"] == 10 and row["submitted_hz"] == 2
                    and row["coordinate_frame"] == "right_forward", f"Unexpected trace clock: {path}:{i}")
            native = np.asarray(row["native_trajectory"], dtype=np.float64)
            require(native.shape == (50, 3) and np.isfinite(native).all(), f"Invalid native plan: {path}:{i}")
            submitted = np.asarray(row["submitted_trajectory"], dtype=np.float64)
            local.append(native[:, :2])
            encoded_xy.append(submitted)
            boxes.append(observed["ego_box"])
            times.append(raw_time / 1_000_000)
    require(len(local) == n and hash_trace.hexdigest() == digest, f"Inference trace changed or incomplete: {path}")
    local = np.stack(local)
    plans = local[:, 4:40:5]
    controller = np.stack([-plans[..., 1], plans[..., 0]], axis=-1)
    require(np.array_equal(controller, np.stack(encoded_xy)), f"Controller and native trajectory differ: {path}")
    return local, plans, np.asarray(boxes, dtype=np.float64), np.asarray(times)


def extract_episode(job):
    from_path = job.episode
    receipt = read_json(from_path / "COMPLETE.json")
    n = receipt["frames"]
    require(receipt["status"] == "complete" and receipt["scenario_id"] == job.scenario, "Receipt identity mismatch")
    metrics = json.loads(verified_data(from_path / "OFFICIAL_METRICS.json", receipt["official_metrics_sha256"]))
    payload = pickle.loads(verified_data(from_path / "data.pkl", receipt["data_sha256"]))
    require(len(payload) == 1 and payload[0]["type"] == "closeloop", "Unexpected physical rollout payload")
    frames = payload[0]["frames"]
    require(n == len(frames) == len(metrics["details"]) and n > 0, "Missing official or physical keyframes")
    native, plan, input_boxes, input_times = read_trace(from_path / "inference.jsonl", n, job.digest)

    indices = np.arange(n)
    score_times = np.asarray([frame["time_stamp"] for frame in frames])
    require(np.array_equal(score_times, input_times + STEP_SECONDS)
            and all(frame["is_key_frame"] and frame["planned_traj"]["timestep"] == 0.5 for frame in frames),
            "Score and input clocks disagree")
    details = {float(key): value for key, value in metrics["details"].items()}
    require(set(details) == set(score_times), "Official details not keyed by score clock")
    scores = np.asarray([[details[t][key] for key in SCORES] for t in score_times])
    require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), "Noncanonical official score")
    post_boxes = np.asarray([frame["ego_box"] for frame in frames])
    require(np.array_equal(post_boxes[:-1], input_boxes[1:]), "Post-step ego differs from the next inference input")
    physical_xy = np.vstack([input_boxes[0, :2], post_boxes[:, :2]])
    rc = np.asarray([frame["rc"] for frame in frames], dtype=np.float64)
    physical = np.asarray([frame["collision"] for frame in frames], dtype=bool)
    end = terminal_type(receipt, n, physical, rc)
    collision_tick = n if end == "contact" else np.inf
    labels = outcome_windows(indices, collision_tick, end, n)

    planned_xy = world_xy(plan, input_boxes)
    expected_post = world_xy(plan, post_boxes)
    official_plan = np.asarray([frame["planned_traj"]["traj"] for frame in frames])
    require(official_plan.shape == (n, 7, 3), "Unexpected horizon of scored plan")
    xy_error = np.linalg.norm(expected_post[:, :7] - official_plan[..., :2], axis=-1)
    require(np.max(xy_error) < 1e-8, "Independent transform differs from official global position")
    delta_pose = np.diff(expected_post, axis=1)
    heading = np.arctan2(delta_pose[..., 1], delta_pose[..., 0])
    yaw_diff = np.abs(np.angle(np.exp(1j * (heading - official_plan[..., 2]))))
    moving = np.linalg.norm(delta_pose, axis=-1) > 1e-8
    yaw_error = np.max(yaw_diff[moving], initial=0)
    require(yaw_error < 1e-5, "Independent heading differs from the scored plan")

    hours = indices[:, None] + np.arange(1, 9)[None, :] * HALF_SECOND
    real_xy = observed_points(physical_xy, hours)
    deviation = np.full((n, 4, 8), np.nan, dtype=np.float64)
    for j, shift in enumerate((0, -1, 1)):
        shifted = real_xy if shift == 0 else observed_points(physical_xy, hours + shift)
        deviation[:, j] = np.linalg.norm(planned_xy - shifted, axis=-1)
    deviation[:, 3, :7] = np.linalg.norm(official_plan[..., :2] - observed_points(physical_xy, hours[:, :7] + 1), axis=-1)
    pre_replan_xy = world_xy(interpolate_native(native, np.array([STEP_SECONDS])), input_boxes)[:, 0]
    prefix_error = np.linalg.norm(pre_replan_xy - post_boxes[:, :2], axis=-1)
    next_candidates = interpolate_native(native[1:], PLAN_SECONDS - STEP_SECONDS)
    next_xy = np.full_like(planned_xy, np.nan)
    next_xy[:-1] = world_xy(next_candidates, input_boxes[1:])
    next_gap = np.linalg.norm(planned_xy - next_xy, axis=-1)
    next_error = np.linalg.norm(next_xy - real_xy, axis=-1)

    path_length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(physical_xy, axis=0), axis=-1))]
    cut = np.minimum(indices[:, None] + EVENT_TICKS, n)
    traveled = path_length[cut] - path_length[indices[:, None]]
    progress = np.r_[np.nan, rc]
    route_change = progress[cut] - progress[indices[:, None]]

    arrays = {
        "input_t_s": input_times, "score_t_s": score_times, "scores": scores, "collisions_post": physical,
        "plan_xy": planned_xy, "real_xy": real_xy, "next_plan_xy": next_xy, "official_plan": official_plan,
        "ego_input_xy": input_boxes[:, :2], "ego_post_xy": post_boxes[:, :2],
        "deviation_m": deviation, "next_plan_gap_m": next_gap, "next_plan_error_m": next_error,
        "prefix_error_m": prefix_error, "event": labels, "full_input_4s": indices + 16 <= n,
        "full_score_4s": indices + 17 <= n, "official_unpadded": indices + INPUT_TO_SCORE_HORIZON <= n,
        "actual_followup_s": (n - indices) * STEP_SECONDS,
        "actual_traveled_m": traveled, "route_change": route_change, "post_route_completion": rc,
        "retrospective_contact_lead_s": (collision_tick - indices) * STEP_SECONDS,
    }
    record = {
        "scenario": job.scenario, "reconstruction": job.reconstruction, "episode": str(from_path), "decisions": n,
        "head": receipt["model"].removeprefix("qwen-"), "seed": receipt["seed"],
        "terminal": end, "complete": receipt["terminal"], "data_sha256": receipt["data_sha256"],
        "official_metrics_sha256": receipt["official_metrics_sha256"], "inference_sha256": job.digest,
        "max_transform_error_m": float(xy_error.max()), "max_transform_yaw_error_rad": float(yaw_error),
    }
    return arrays, record


def read_job(index_and_job):
    i, job = index_and_job
    try:
        arrays, record = extract_episode(job)
        arrays["episode_id"] = np.full(len(arrays["input_t_s"]), i, dtype=np.int32)
        return arrays, record, None
    except (ValueError, OSError, KeyError, TypeError, IndexError, pickle.UnpicklingError) as error:
        return None, None, {"episode": str(job.episode), "error": str(error), "index": i}


def coverage_output(output, sample):
    protocol_sha = check_protocol(output)
    cases = jobs()
    if sample:
        ids = [6 * i + 3 * h + s for h in (0, 1) for s in (0, 1, 2) for i in (
            15 + 12 * s + 8 * h, 130 + 9 * s + 7 * h, 240 + 8 * s + 6 * h, 340 + 10 * s + 5 * h,
        )]
    else:
        ids = list(range(len(cases)))
    selected = list(enumerate(cases[i] for i in ids))
    parts, records, failed = [], [None] * len(ids), []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (arrays, record, error) in enumerate(pool.map(read_job, selected)):
            if error is None:
                parts.append(arrays)
                records[i] = record
            else:
                failed.append(error)
            if (i + 1) % 200 == 0 or i + 1 == len(ids):
                print(f"Validated rollout {i + 1}/{len(ids)}, failures={len(failed)}", flush=True)
    require(parts, f"No validated rollouts: {failed[:3]}")
    frames = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    snapshot = output / "raw-frames.npz"
    frame_sha = write_npz(snapshot, **frames)
    write_json(output / "coverage.json", {
        "protocol_sha256": protocol_sha, "requested": len(ids), "verified": len(parts),
        "failures": failed, "reconstructions": sorted({row["reconstruction"] for row in records if row}),
        "decisions": len(frames["episode_id"]), "records": records, "frames_sha256": frame_sha,
    })


class Bootstrap:
    def __init__(self, cluster):
        labels, self.inverse = np.unique(cluster, return_inverse=True)
        self.groups = len(labels)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        self.weights = rng.multinomial(self.groups, np.full(self.groups, 1 / self.groups), size=BOOTSTRAP_REPS)

    def rate(self, numerator, denominator):
        return self.mean(numerator, denominator, finite_assured=True)

    def mean(self, values, selection, finite_assured=False):
        chosen = selection if finite_assured else selection & np.isfinite(values)
        n = np.bincount(self.inverse[chosen], minlength=self.groups)
        if not n.any():
            return {"n": 0, "groups": 0, "mean": None, "cluster_ci95": None}
        totals = np.bincount(self.inverse[chosen], weights=values[chosen], minlength=self.groups)
        ns = self.weights @ n
        with_labels = ns > 0
        draws = (self.weights @ totals)[with_labels] / ns[with_labels]
        return {"n": int(n.sum()), "groups": int(np.count_nonzero(n)), "mean": float(totals.sum() / n.sum()),
                "cluster_ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def warnings_of(scores):
    nc, dac, ttc, comfort, _ = scores.T
    return {"nc": nc == 0, "dac": dac < 1, "ttc": ttc == 0, "comfort": comfort == 0,
            "nc_or_ttc": (nc == 0) | (ttc == 0)}


def contingency(bootstrap, y, warn, subset):
    known = subset & (y >= 0)
    positive = known & (y == 1)
    negative = known & (y == 0)
    tp = positive & warn
    fp = negative & warn
    tn = negative & ~warn
    fn = positive & ~warn
    return {
        "eligible": int(subset.sum()), "unknown_or_ineligible": int((subset & ~known).sum()),
        "tp": int(tp.sum()), "fp": int(fp.sum()), "tn": int(tn.sum()), "fn": int(fn.sum()),
        "sensitivity": bootstrap.rate(warn, positive),
        "specificity": bootstrap.rate(~warn, negative),
        "positive_predictive_value": bootstrap.rate(positive, known & warn),
        "negative_predictive_value": bootstrap.rate(negative, known & ~warn),
        "collision_rate": bootstrap.rate(positive, known),
    }


def frame_statistics(bootstrap, d, presets, warnings):
    results = {}
    for subset_name, selected in presets.items():
        quality = {score: bootstrap.mean(d["scores"][:, i], selected) for i, score in enumerate(SCORES)}
        prevalence = {name: bootstrap.rate(flag, selected) for name, flag in warnings.items()}
        by_clock = {}
        for i, anchor in enumerate(ANCHORS):
            by_clock[anchor] = {}
            for j, duration in enumerate(EVENT_SECONDS):
                y = d["event"][:, i, j]
                by_clock[anchor][str(duration)] = {
                    name: contingency(bootstrap, y, flag, selected) for name, flag in warnings.items()
                }
        results[subset_name] = {"frames": int(selected.sum()), "quality_means": quality,
                                "alerts": prevalence, "event_comparisons": by_clock}
    return results


def kinematics(bootstrap, d, cohorts, warnings):
    actual_4s = d["event"][:, 0, -1]
    warn = warnings["nc"]
    native_deviation = d["deviation_m"][:, 0]
    next_gain = native_deviation - d["next_plan_error_m"]
    flags = (warn & (actual_4s == 0), warn & (actual_4s == 1),
             ~warn & (actual_4s == 0), ~warn & (actual_4s == 1))
    out = {}
    for name, condition in cohorts.items():
        out[name] = {}
        for label, fixed in zip(STRATA, flags, strict=True):
            mask = fixed & condition
            values = {
                "frames_in_stratum": int(mask.sum()),
                "initial_0_25s_tracking_error": bootstrap.mean(d["prefix_error_m"], mask),
                "horizons": {},
            }
            for j, time in enumerate(PLAN_SECONDS):
                original = native_deviation[:, j]
                next_dist = d["next_plan_gap_m"][:, j]
                where_next_observed = mask & np.isfinite(next_gain[:, j])
                result = {
                    "input_anchored_deviation_m": bootstrap.mean(original, mask),
                    "input_minus_step_deviation_m": bootstrap.mean(d["deviation_m"][:, 1, j], mask),
                    "input_plus_step_deviation_m": bootstrap.mean(d["deviation_m"][:, 2, j], mask),
                    "score_anchored_deviation_m": bootstrap.mean(d["deviation_m"][:, 3, j], mask),
                    "next_plan_difference_m": bootstrap.mean(next_dist, where_next_observed),
                    "next_plan_error_gain_m": bootstrap.mean(next_gain[:, j], mask),
                    "next_plan_closer_fraction": bootstrap.rate(next_gain[:, j] > 0, where_next_observed),
                }
                for bound in ERROR_THRESHOLD:
                    result[f"deviation_ge_{bound:g}m"] = bootstrap.rate(original >= bound, mask & np.isfinite(original))
                if time in EVENT_SECONDS:
                    idx = int(np.flatnonzero(EVENT_SECONDS == time)[0])
                    result["actual_traveled_m_to_horizon_or_terminal"] = bootstrap.mean(d["actual_traveled_m"][:, idx], mask)
                    result["actual_route_change_to_horizon_or_terminal"] = bootstrap.mean(d["route_change"][:, idx], mask)
                values["horizons"][str(time)] = result
            out[name][label] = values
    return out


def lead_statistics(records, d, warnings):
    outcome_records = []
    offset = 0
    for i, record in enumerate(records):
        if not record:
            continue
        batch = slice(offset, offset + record["decisions"])
        offset = batch.stop
        if record["terminal"] != "contact":
            continue
        leads = d["retrospective_contact_lead_s"][batch]
        recent = (leads > 0) & (leads <= 4)
        selected = {"episode_id": i}
        for name, flags in warnings.items():
            usable = recent & flags[batch]
            selected[name] = float(leads[usable].max(initial=0))
        outcome_records.append(selected)
    if not outcome_records:
        return {"episodes": 0, "alerts": {}, "per_episode": []}
    group = np.asarray([records[row["episode_id"]]["reconstruction"] for row in outcome_records])
    boot = Bootstrap(group)
    masks = np.ones(len(group), dtype=bool)
    result = {}
    for name in warnings:
        t = np.asarray([row[name] for row in outcome_records])
        result[name] = {
            "warning_within_last_4s": boot.rate(t > 0, masks),
            "lead_at_least_0_5s": boot.rate(t >= 0.5, masks),
            "lead_at_least_1s": boot.rate(t >= 1, masks),
            "lead_at_least_2s": boot.rate(t >= 2, masks),
            "only_score_anchor_contact_0_25s": boot.rate(t == 0.25, masks),
            "mean_lead_s_given_warning": boot.mean(t, t > 0),
        }
    return {"episodes": len(outcome_records), "alerts": result, "per_episode": outcome_records}


def draw_figure(output, summary):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))
    from matplotlib import pyplot as plt

    plot = summary["geometry"]["known_contact_or_horizon"]
    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout="constrained")
    for key, vals in plot.items():
        y = [vals["horizons"][str(time)]["input_anchored_deviation_m"] for time in PLAN_SECONDS]
        plotting = [(t, v) for t, v in zip(PLAN_SECONDS, y) if v["mean"] is not None]
        if not plotting:
            continue
        x = [t for t, _ in plotting]
        means = [v["mean"] for _, v in plotting]
        lo = [v["cluster_ci95"][0] for _, v in plotting]
        hi = [v["cluster_ci95"][1] for _, v in plotting]
        names = {"nc0_no_collision": "NC=0, no contact", "nc0_collision": "NC=0, contact",
                 "nc1_no_collision": "NC=1, no contact", "nc1_collision": "NC=1, contact"}
        ax.plot(x, means, marker="o", markersize=3, label=names[key])
        ax.fill_between(x, lo, hi, alpha=0.13)
    ax.set(xlabel="Time after model input (s)", ylabel="Plan-to-executed XY distance (m)",
           title="HUGSIM plan divergence by retrospective NC and actual contact")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(output / "plan-divergence.png", dpi=170)
    plt.close(fig)


def summarize(output):
    protocol_sha = check_protocol(output)
    cov = read_json(output / "coverage.json")
    raw = output / "raw-frames.npz"
    require(cov["protocol_sha256"] == protocol_sha and sha256(raw) == cov["frames_sha256"],
            "Replanning data do not match the locked protocol")
    with np.load(raw, allow_pickle=False) as source:
        d = {key: source[key] for key in source.files}
    records = cov["records"]
    cluster = np.asarray([record["reconstruction"] if record else "" for record in records])[d["episode_id"]]
    boot = Bootstrap(cluster)
    warnings = warnings_of(d["scores"])
    sizes = {
        "all_archived_frames": np.ones(len(cluster), dtype=bool),
        "known_input_4s_or_endpoint": d["event"][:, 0, -1] >= 0,
        "strict_input_full_4s": d["full_input_4s"],
        "strict_score_full_4s": d["full_score_4s"],
        "official_3_5s_actor_window_unpadded": d["official_unpadded"],
        "exclude_immediate_transition_contact": ~d["collisions_post"],
    }
    cohorts = {
        "known_contact_or_horizon": sizes["known_input_4s_or_endpoint"],
        "strict_input_full_4s": sizes["strict_input_full_4s"],
    }
    episode_records = [row for row in records if row]
    terminal_labels = np.asarray([row["terminal"] for row in episode_records])
    episode_boot = Bootstrap(np.asarray([row["reconstruction"] for row in episode_records]))
    summary = {
        "verified_episodes": cov["verified"], "requested_episodes": cov["requested"],
        "failures": cov["failures"], "decisions": cov["decisions"], "reconstructions": len(cov["reconstructions"]),
        "terminal": {name: int((terminal_labels == name).sum()) for name in TERM},
        "terminal_rate": {name: episode_boot.rate(terminal_labels == name, np.ones(len(terminal_labels), dtype=bool))
                          for name in TERM},
        "max_independent_xy_transform_error_m": max(row["max_transform_error_m"] for row in records if row),
        "max_independent_yaw_transform_error_rad": max(row["max_transform_yaw_error_rad"] for row in records if row),
        "score_anchor_already_contact_frames": int(d["collisions_post"].sum()),
        "official_future_obstacle_padding_frames": int((~d["official_unpadded"]).sum()),
        "event_time_s": EVENT_SECONDS.tolist(), "plan_time_s": PLAN_SECONDS.tolist(),
        "analysis_protocol_sha256": protocol_sha, "raw_frames_sha256": sha256(raw),
        "frame_statistics": frame_statistics(boot, d, sizes, warnings),
        "geometry": kinematics(boot, d, cohorts, warnings),
        "retrospective_contact_lead": lead_statistics(cov["records"], d, warnings),
    }
    write_json(output / "summary.json", summary)
    draw_figure(output, summary)
    print(f"Analysis complete: {cov['verified']} rollouts, {cov['decisions']} decisions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "smoke", "extract", "summarize"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    require(PILOT in output.parents, f"Output must be within {PILOT}")
    if args.stage == "lock":
        lock_protocol(output)
    elif args.stage in ("extract", "smoke"):
        coverage_output(output, args.stage == "smoke")
    else:
        summarize(output)


if __name__ == "__main__":
    main()
