"""Measure synchronized geometric changes in accepted NAVTEST plans and tracker paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "path-preservation"
CLOCK = RESULTS / "projection/clock-v2-test"
POSE = RESULTS / "projection/projection-v2-test"
RECOG = RESULTS / "public_recog/dlc-raw-score-v2"
VENDOR = Path("/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2")
sys.path[:0] = [str(VENDOR), str(ROOT / "src/projection")]
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
from clock_policy import clock_bank
from method import bank as pose_bank

ARMS = ("anchored", "rlsmooth", "free_clock", "free_rl", "low")
COUNT = 12146


def read(path):
    return json.loads(path.read_bytes())


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def snapshot(directory):
    header = (directory / "protocol.json").read_bytes()
    protocol = json.loads(header)
    accepted = read(directory / "acceptance.json")
    digest = sha(header)
    assert (accepted["status"], accepted["scenes"], accepted["protocol_sha256"]) == ("accepted", COUNT, digest)
    assert (protocol["version"], protocol["split"]) == (2, "TEST")
    return protocol, digest


def coordinates(poses):
    if poses.shape != (8, 3) or not np.isfinite(poses).all():
        raise ValueError("Expected eight finite ego-frame poses")
    return np.vstack((np.zeros((1, 2)), poses[:, :2]))


def normalized_arc(xy):
    cumul = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    length = float(cumul[-1])
    if length == 0:
        return np.array([0., 1.]), np.repeat(xy[:1], 2, axis=0), length
    u = cumul / length
    keep = np.r_[True, np.diff(u) > 0]
    return u[keep], xy[keep], length


def separation(reference, candidate):
    u1, xy1, _ = reference
    u2, xy2, _ = candidate
    u = np.union1d(u1, u2)
    dx = np.interp(u, u1, xy1[:, 0]) - np.interp(u, u2, xy2[:, 0])
    dy = np.interp(u, u1, xy1[:, 1]) - np.interp(u, u2, xy2[:, 1])
    return float(np.max(np.hypot(dx, dy)))


def invariants():
    base = normalized_arc(np.array([(0., 0.), (2., 0.)]))
    same = normalized_arc(np.array([(0., 0.), (1., 0.), (1., 0.), (2., 0.), (2., 0.)]))
    stop = normalized_arc(np.zeros((4, 2)))
    turn = normalized_arc(np.array([(0., 0.), (0., 1.), (2., 0.)]))
    reverse = normalized_arc(np.array([(2., 0.), (0., 0.)]))
    assert separation(base, same) == separation(stop, stop) == 0
    assert separation(base, stop) == separation(base, reverse) == 2
    corner = 1 / (1 + np.sqrt(5))
    assert np.isclose(separation(base, turn), np.hypot(2 * corner, 1))


def check_array(state):
    if state.shape != (41, StateIndex.size()) or not np.isfinite(state).all():
        raise ValueError("Expected 41 finite 10 Hz simulated states including the shared start")
    return state


def parse_tracks(records, arm_key, wanted):
    bank = {}
    for row in records:
        arm = row[arm_key]
        if arm in wanted:
            key = (row["token"], arm)
            assert key not in bank
            bank[key] = check_array(row["ego_simulated_states"]), row["log_name"], row["start_time"]
    return bank


def qwen_inputs(directory, shard, binding):
    source = directory / "inputs" / f"{shard}.jsonl.gz"
    payload = source.read_bytes()
    meta = read(directory / "raw" / f"{shard}.json")
    assert (meta["identity"]["run_hash"], meta["identity"]["source_sha256"]) == binding
    assert sha(payload) == meta["input_sha256"]
    rows = {row["token"]: row for row in map(json.loads, gzip.decompress(payload).splitlines())}
    assert list(rows) == meta["identity"]["tokens"]
    return rows, meta


def qwen_tracks(directory, shard, meta, wanted):
    payload = (directory / "raw" / f"{shard}.pkl.gz").read_bytes()
    assert sha(payload) == meta["score_sha256"]
    rows = parse_tracks(pickle.loads(gzip.decompress(payload)), "arm", wanted)
    assert len(rows) == len(meta["identity"]["tokens"]) * len(wanted)
    return rows


def scene_metrics(token, log, plans, tracks):
    source = plans["bb"]
    path = normalized_arc(coordinates(source))
    length = path[2]
    row = dict(token=token, log_name=log, bb_terminal_heading_rad=float(source[-1, 2]),
               turning_subset=bool(15 <= length <= 45 and abs(source[-1, 2]) > np.pi / 4))
    baseline, baseline_log, baseline_time = tracks[(token, "bb")]
    assert baseline_log == log
    xy = baseline[:, :2]
    tracked = normalized_arc(xy - xy[0])
    row.update(bb_submitted_length_m=length, bb_tracked_length_m=tracked[2])
    for arm in ARMS:
        submitted = normalized_arc(coordinates(plans[arm]))
        state, track_log, time = tracks[(token, arm)]
        assert track_log == log and time == baseline_time
        np.testing.assert_array_equal(state[0], baseline[0])
        track_xy = state[:, :2] - xy[0]
        candidate = normalized_arc(track_xy)
        row.update({
            f"{arm}_submitted_max_m": separation(path, submitted),
            f"{arm}_submitted_endpoint_m": float(np.linalg.norm(plans[arm][-1, :2] - source[-1, :2])),
            f"{arm}_submitted_length_m": submitted[2],
            f"{arm}_tracked_max_m": separation(tracked, candidate),
            f"{arm}_tracked_endpoint_m": float(np.linalg.norm(state[-1, :2] - xy[-1])),
            f"{arm}_tracked_length_m": candidate[2],
        })
    return row


def qwen_shard(job):
    shard, clock_bind, pose_bind = job
    clock_rows, clock_meta = qwen_inputs(CLOCK, shard, clock_bind)
    pose_rows, pose_meta = qwen_inputs(POSE, shard, pose_bind)
    assert list(clock_rows) == list(pose_rows)
    clock_tracks = qwen_tracks(CLOCK, shard, clock_meta, ("bb", "anchored", "free_clock", "low"))
    pose_tracks = qwen_tracks(POSE, shard, pose_meta, ("bb", "rlsmooth", "free_rl", "low"))
    results = []
    for token, before in clock_rows.items():
        after = pose_rows[token]
        assert all(before[k] == after[k] for k in ("log_id", "query", "twist", "observed_state"))
        plans = {arm: np.asarray((after if arm in ("rlsmooth", "free_rl") else before)["candidates"][arm])
                 for arm in ("bb", *ARMS)}
        parity = {}
        for arm in ("bb", "low"):
            np.testing.assert_array_equal(before["candidates"][arm], after["candidates"][arm])
            state1, log1, time1 = clock_tracks[(token, arm)]
            state2, log2, time2 = pose_tracks[(token, arm)]
            assert (log1, time1) == (log2, time2)
            np.testing.assert_array_equal(state1[0], state2[0])
            np.testing.assert_allclose(state1, state2, rtol=0, atol=5e-8)
            delta = np.abs(state1 - state2)
            parity[f"{arm}_cross_run_xy_max_abs_m"] = float(delta[:, :2].max())
            parity[f"{arm}_cross_run_non_xy_max_abs"] = float(delta[:, 2:].max())
        results.append({**scene_metrics(token, before["log_id"], plans, {**pose_tracks, **clock_tracks}), **parity})
    return results


def check_tokens(directory, rows, names):
    required = {row["token"]: row["log_name"] for row in rows}
    assert len(required) == len(rows) == COUNT
    for arm in names:
        with gzip.open(directory / f"{arm}.csv.gz", "rt") as stream:
            table = list(csv.DictReader(stream))
        assert len(table) == COUNT and {r["token"]: r["log_name"] for r in table} == required


def summarize(rows):
    frame = pd.DataFrame(rows).set_index("token", verify_integrity=True).sort_index()
    metrics = [f"{arm}_{kind}_{name}_m" for arm in ARMS
               for kind in ("submitted", "tracked") for name in ("max", "endpoint")]
    panels = {}
    for panel, indices in (("all", frame.index), ("turning", frame.index[frame.turning_subset])):
        sub = frame.loc[indices]
        values = sub[metrics]
        quantiles = values.quantile([.5, .95])
        panels[panel] = {
            "n": len(sub),
            "percentiles_m": {key: {"median": quantiles[key][.5], "p95": quantiles[key][.95]} for key in metrics},
            "fraction_anchored_nearer_than_rlsmooth": {kind: float((sub[f"anchored_{kind}_max_m"] <
                                                                    sub[f"rlsmooth_{kind}_max_m"]).mean())
                                                        for kind in ("submitted", "tracked")},
            "zero_length_native": {kind: int((sub[f"bb_{kind}_length_m"] == 0).sum())
                                   for kind in ("submitted", "tracked")},
        }
    return frame, panels


def save(family, rows, source, elapsed):
    frame, panels = summarize(rows)
    if family == "qwen":
        reference = read(RESULTS / "decision-example.json")
        turning = frame[frame.turning_subset]
        assert len(turning) == reference["eligible"] == 1081
        assert turning.index[len(turning) // 2] == reference["token"]
    result = {
        "status": "accepted", "cohort": "NAVTEST, 4 seconds, single-stage NAVSIM v2 tracker",
        "family": family, "source": source, "n": len(frame), "groups": panels,
        "definition": ("Maximum Euclidean distance at the same normalized cumulative arc fraction. Include origin for "
                       "submission and shared initial state for tracking. Convert tracked XY to a common origin without "
                       "rotating either path, which leaves Euclidean distance unchanged. The difference vector is affine "
                       "between the union of normalized knots and its norm is convex, so testing the union gives "
                       "the exact maximum for the polylines, up to floating point. Repeated knots are removed and a "
                       "zero-length curve is treated as constant. Forward correspondence and the executed range matter."),
        "turn_filter": "Input-only native RL submitted length in [15,45] m and abs(terminal heading) > pi/4.",
        "arm_definitions": {"anchored": "measured-speed cubic clock along native RL lookup curve",
                            "rlsmooth": "direct whole-pose cubic with observed initial twist",
                            "free_clock": "free-initial-speed cubic clock along native RL lookup curve",
                            "free_rl": "direct whole-pose cubic with free initial twist",
                            "low": "projected two-head residual"},
        "sources_sha256": {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__).read_bytes())},
        "elapsed_seconds": elapsed,
    }
    parity_keys = [key for key in frame if "_cross_run_" in key]
    if parity_keys:
        result["cross_run_tracker_parity"] = {"pointwise_maximum": {key: float(frame[key].max())
                                                               for key in parity_keys},
                                              "strict_identity": "submitted plans and initial tracker state",
                                              "atol": 5e-8}
    csv_target = OUTPUT / f"{family}-scenes.csv.gz"
    frame.to_csv(csv_target, compression={"method": "gzip", "mtime": 0})
    result["scene_table"] = csv_target.name
    result["scene_table_sha256"] = sha(csv_target.read_bytes())
    target = OUTPUT / f"{family}-summary.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for panel, values in panels.items():
        print(family, panel, values["n"])
        summary = values["percentiles_m"]
        for arm in ARMS:
            fields = (f"{arm}_submitted_max_m", f"{arm}_tracked_max_m", f"{arm}_tracked_endpoint_m")
            print(arm, *[tuple(round(v, 4) for v in summary[key].values()) for key in fields], flush=True)


def qwen(workers):
    start = monotonic()
    clock_meta, clock_hash = snapshot(CLOCK)
    pose_meta, pose_hash = snapshot(POSE)
    assert clock_meta["seed"] == pose_meta["seed"] == 20261122
    assert clock_meta["sources"] == pose_meta["sources"]
    jobs = [(shard, (clock_hash, source), (pose_hash, source))
            for shard, source in sorted(clock_meta["sources"].items())]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(qwen_shard, jobs) for row in batch]
    check_tokens(CLOCK, rows, ("bb", "anchored", "free_clock", "low"))
    check_tokens(POSE, rows, ("bb", "rlsmooth", "free_rl", "low"))
    save("qwen", rows, {str(CLOCK.relative_to(ROOT)): clock_hash, str(POSE.relative_to(ROOT)): pose_hash},
         monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    invariants()
    qwen(args.workers)


if __name__ == "__main__":
    main()
