"""Freeze a TRAIN-only adjacent-pair pilot and compute official NAVSIM v2.2 EC matrices."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np

import clean_bank as bank
from clean_bank_api import CleanLabels
from clean_bank_score import V2_FIELDS


ROOT = bank.TASK / "cache/recourse_native"
EVIDENCE = bank.TASK / "evidence/recourse_native"
VERSION = "v2.2"
SEED = 20261202
SOURCE_LABELS = bank.ROOT / "v2.2-TRAIN-20k"
CATALOGUE = bank.ROOT / "TRAIN-20k.json"
EXCLUDED = bank.ROOT / "TRAIN-4k.json"
CODEBOOK = bank.ROOT / "BANK.npz"
GATES = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance")
WEIGHTED = {"ego_progress": 5, "time_to_collision_within_bound": 5, "lane_keeping": 2, "history_comfort": 2}
EC_WEIGHT = 2
FEATURES = ("acceleration", "jerk", "yaw_rate", "yaw_accel")


def binding():
    return {str(p): bank.score.digest(p) for p in (
        bank.DATA, CATALOGUE, EXCLUDED, SOURCE_LABELS / "complete.json", CODEBOOK,
        bank.score.NAVSIM_V2 / "navsim/planning/script/run_pdm_score_one_stage.py",
        *(bank.score.NAVSIM_V2 / "navsim/planning/simulation/planner/pdm_planner/scoring" / p
          for p in ("scene_aggregator.py", "pdm_comfort_metrics.py")),
    )}


def draw(buckets, sessions, count):
    ordered = [buckets[s] for s in sessions]
    stream = (pairs[offset] for offset in range(max(map(len, ordered)))
              for pairs in ordered if offset < len(pairs))
    result = []
    for _ in range(count):
        pair = next(stream, None)
        if pair is None:
            raise ValueError("Recording split has too few eligible adjacent pairs")
        result.append(pair)
    return result


def nominate():
    train20k = bank.score.read(CATALOGUE)
    excluded = bank.score.read(EXCLUDED)
    indices = {token: i for i, token in enumerate(train20k["tokens"])}
    allowed = indices.keys() - set(excluded["tokens"])
    if (len(indices), len(allowed), len(excluded["tokens"])) != (20000, 16000, 4000) or (
            train20k["tokens"][:4000] != excluded["tokens"] or train20k["split"] != "TRAIN" or excluded["split"] != "TRAIN"):
        raise ValueError("TRAIN roster is no longer the frozen nested split")
    source = bank.score.read(bank.DATA)
    logs = defaultdict(list)
    for i in source["indices"]["TRAIN"]:
        row = source["rows"][i]
        if row["token"] in allowed:
            logs[row["log_name"]].append(row)
    if sum(map(len, logs.values())) != len(allowed):
        raise ValueError("TRAIN metadata did not bind every eligible token")
    eligible = defaultdict(list)
    for log, rows in logs.items():
        rows.sort(key=lambda r: r["frame_index"])
        for first, second in zip(rows, rows[1:]):
            if second["frame_index"] - first["frame_index"] != 1:
                continue
            if first["session"] != second["session"] or first["raw_path"] != second["raw_path"]:
                raise ValueError("Expected contiguous observations in one raw recording segment")
            prev, now = first["token"], second["token"]
            eligible[first["session"]].append({"log_name": log, "session": first["session"],
                "token_prev": prev, "token_next": now, "idx_prev20k": indices[prev], "idx_next20k": indices[now],
                "frame_prev": first["frame_index"], "frame_next": second["frame_index"]})
    sessions = sorted(eligible, key=lambda s: bank.hash_key(f"recourse/session:{s}", SEED))
    if len(sessions) != 130:
        raise ValueError("Unexpected TRAIN recordings in the candidate pool")
    for pairs in eligible.values():
        pairs.sort(key=lambda r: bank.hash_key(f"recourse/pair:{r['token_prev']}:{r['token_next']}", SEED))
    partition = ("train", "holdout")
    session_groups = dict(zip(partition, (sessions[:96], sessions[96:]), strict=True))
    return eligible, session_groups


def prepare():
    eligible, session_groups = nominate()
    partition = tuple(session_groups)
    selected = {name: draw(eligible, session_groups[name], count)
                for name, count in zip(partition, (768, 256), strict=True)}
    source_identity = binding()
    for name, count in (("train-1024", None), ("smoke", 4)):
        rows = [row | {"partition": phase} for phase in partition for row in selected[phase][:count]]
        manifest = {"scope": "TRAIN-20k minus TRAIN-4k; same-log consecutive source frames", "seed": SEED,
                    "source_sha256": source_identity, "eligible_pairs": sum(map(len, eligible.values())),
                    "eligible_source_recordings": len(eligible), "candidate_count_per_frame": bank.K,
                    "assigned_recordings": session_groups, "pairs": rows}
        output = ROOT / name
        output.mkdir(parents=True, exist_ok=True)
        dest = output / "panel.json"
        if dest.is_file():
            if bank.score.read(dest) != manifest:
                raise ValueError(f"Frozen panel changed at {dest}")
        else:
            bank.score.dump(dest, manifest)
        print(f"{name}: {len(rows)} pairs, {len({r['session'] for r in rows})} recordings", flush=True)


def score_with_comfort(metrics, ec):
    """Combine a later frame's ordered clean metrics with valid EC (NaN means absent)."""
    components = {name: metrics[..., i] for i, name in enumerate(V2_FIELDS)}
    gate = np.prod(np.stack([components[name] for name in GATES]), axis=0)
    non_ec = sum(weight * components[name] for name, weight in WEIGHTED.items())
    valid = np.isfinite(ec)
    total_weight = sum(WEIGHTED.values()) + EC_WEIGHT * valid
    return gate * ((non_ec + EC_WEIGHT * np.where(valid, ec, 0)) / total_weight)


def initialize():
    global poses
    bank.score.initialize(VERSION, "TRAIN", bank.INTERVAL, ROOT / "runtime")
    with np.load(CODEBOOK, allow_pickle=False) as source:
        poses = source["poses"].astype(np.float64)
    if poses.shape != (bank.CLUSTERS, 8, 3) or not np.isfinite(poses).all():
        raise ValueError("Expected the original TRAIN action bank")


def simulate(token, location, ids):
    from navsim.common.dataclasses import Trajectory
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array

    log, path = location
    cache = bank.score.load_cache(path)
    bank.score.verify_cache_identity(cache, VERSION, log, token)
    ego = cache.ego_state
    if cache.scene_type != SceneFrameType.ORIGINAL or ego.time_point.time_us != cache.timepoint.time_us:
        raise ValueError(f"Not an observed original frame at {token}")
    commands = [transform_trajectory(Trajectory(poses[i], bank.score.trajectory_sampling), ego) for i in ids]
    samples = np.stack([get_trajectory_as_array(traj, bank.score.sampling, ego.time_point) for traj in commands])
    states = bank.score.simulator.simulate_proposals(samples, ego)
    if states.shape != (bank.K, 41, 11) or not np.isfinite(states).all():
        raise ValueError(f"Unexpected executed state rollouts at {token}")
    initial = ego_state_to_state_array(ego)
    np.testing.assert_array_equal(states[:, 0], np.broadcast_to(initial, states[:, 0].shape))
    return cache, states, initial


def ec_matrix(prev, current, sampling_times):
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as comfort

    f_current = comfort.extract_features(current, sampling_times)
    f_prev = comfort.extract_features(prev, sampling_times)
    thresholds = tuple(float(getattr(comfort, f"{key}_threshold")) for key in FEATURES)
    comparisons = []
    margins = []
    for key, threshold in zip(FEATURES, thresholds, strict=True):
        # Previous menu is the row axis, current menu is the column axis.
        diff = f_current[key][None, :, :] - f_prev[key][:, None, :]
        rms = comfort.calculate_rms(diff.reshape(bank.K ** 2, -1)).reshape(bank.K, bank.K)
        if not np.isfinite(rms).all():
            raise ValueError("Non-finite official EC feature differences")
        comparisons.append(rms <= threshold)
        margins.append(np.abs(rms - threshold))
    return np.logical_and.reduce(comparisons), np.min(margins, axis=0), thresholds


def check_pair(row, prev, current, caches, ids, metrics):
    import pandas as pd
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import SceneAggregator

    before, now = caches
    t_before, t_now = [cache.timepoint.time_s for cache in caches]
    gap = t_now - t_before
    dt = bank.score.sampling.interval_length
    if not 0 < gap < 0.55:
        raise ValueError(f"Invalid official adjacency gap {gap} at {row['token_prev']}, {row['token_next']}")
    overlap = round(gap / dt)
    if not 1 <= overlap <= 5:
        raise ValueError("Invalid EC shift on the official 0.1 s simulation grid")
    before_cut = prev[:, overlap:]
    now_cut = current[:, :-overlap]
    times = np.arange(now_cut.shape[1]) * dt
    matrix, margins, thresholds = ec_matrix(before_cut, now_cut, times)
    rng = np.random.default_rng(int.from_bytes(bank.hash_key(row["token_next"], SEED)[:8], "little"))
    random = rng.choice(bank.K ** 2, 16, replace=False)
    nearest = np.argsort(margins, axis=None, kind="stable")[:8]
    corners = [0, bank.K - 1, bank.K * (bank.K - 1), bank.K ** 2 - 1]
    i, j = np.unravel_index(np.unique(np.concatenate((random, nearest, corners))), matrix.shape)
    native = ego_is_two_frame_extended_comfort(now_cut[j], before_cut[i], times)
    np.testing.assert_array_equal(matrix[i, j], native)

    # Independently call the official end-to-end singleton and scene aggregation on one pair.
    a, b = np.unravel_index(random[0], matrix.shape)
    past_score = bank.score.score_plan(before, poses[ids[0][a]], VERSION, "TRAIN", row["log_name"], row["token_prev"])
    now_score = bank.score.score_plan(now, poses[ids[1][b]], VERSION, "TRAIN", row["log_name"], row["token_next"])
    state_error = metric_error = 0.0
    for baked, index, actual, expected in ((past_score, a, prev, metrics[0]), (now_score, b, current, metrics[1])):
        native_states = baked["ego_simulated_states"]
        np.testing.assert_allclose(actual[index, :, :2], native_states[:, :2], rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual[index, :, 2:], native_states[:, 2:], rtol=0, atol=1e-10)
        state_error = max(state_error, float(np.abs(actual[index] - native_states).max()))
        observed = np.asarray([baked[k] for k in V2_FIELDS[:-1]])
        gates = [V2_FIELDS.index(k) for k in GATES]
        np.testing.assert_array_equal(observed[gates], expected[index, gates])
        np.testing.assert_allclose(observed, expected[index, :-1], rtol=0, atol=1e-14)
        metric_error = max(metric_error, float(np.abs(observed - expected[index, :-1]).max()))
    df = pd.DataFrame([past_score, now_score]).set_index("token")
    aggregates = SceneAggregator(row["token_next"], row["token_prev"], df, bank.score.sampling).aggregate_scores(one_stage_only=True)
    if aggregates["token"].tolist() != [row["token_next"]]:
        raise ValueError("Official EC was assigned to an unexpected frame")
    np.testing.assert_array_equal(aggregates["two_frame_extended_comfort"].to_numpy(), [matrix[a, b]])
    df["two_frame_extended_comfort"] = aggregates.set_index("token")["two_frame_extended_comfort"]
    final = compute_final_scores(df)["score"].to_numpy()
    expected = [metrics[0][a, -1], score_with_comfort(metrics[1][b], matrix[a, b])]
    np.testing.assert_allclose(final, expected, rtol=0, atol=1e-14)
    return {"ec": matrix, "gap_seconds": gap, "time_us": [cache.timepoint.time_us for cache in caches],
            "overlap_steps": overlap, "official_matrix_cells_checked": len(i), "thresholds": thresholds,
            "max_official_score_error": float(np.abs(final - expected).max()),
            "max_official_state_error": state_error, "max_official_metric_error": metric_error}


def process_log(task):
    rows, locations, ids, metrics = task
    unique = {token: simulate(token, location, ids[token]) for token, location in locations.items()}
    results = []
    for ix, row in rows:
        tokens = (row["token_prev"], row["token_next"])
        left, right = [unique[token] for token in tokens]
        result = check_pair(row, left[1], right[1], (left[0], right[0]), [ids[t] for t in tokens], [metrics[t] for t in tokens])
        results.append((ix, result | {"initial_prev": left[2], "initial_next": right[2]}))
    return results


def native_time(task):
    from navsim.common.enums import SceneFrameType

    token, (log, path) = task
    cache = bank.score.load_cache(path)
    bank.score.verify_cache_identity(cache, VERSION, log, token)
    if cache.scene_type != SceneFrameType.ORIGINAL or cache.ego_state.time_point.time_us != cache.timepoint.time_us:
        raise ValueError(f"Not an original scene time at {token}")
    return token, cache.timepoint.time_us


def official_mapping(rows, token_times):
    import pandas as pd
    from navsim.common.enums import SceneFrameType
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    from nuplan.common.actor_state.state_representation import TimePoint

    frames = {}
    for row in rows:
        for side in ("prev", "next"):
            token = row[f"token_{side}"]
            frame = {"token": token, "log_name": row["log_name"], "start_time": TimePoint(token_times[token]).time_s,
                     "frame_type": SceneFrameType.ORIGINAL}
            if frames.setdefault(token, frame) != frame:
                raise ValueError("Frame metadata differed across selected pairs")
    return infer_start_adjacent_mapping(pd.DataFrame(frames.values()))


def filter_adjacent(rows, times):
    from nuplan.common.actor_state.state_representation import TimePoint

    native = official_mapping(rows, times)
    accepted = []
    for row in rows:
        prev, next_ = row["token_prev"], row["token_next"]
        dt = TimePoint(times[next_]).time_s - TimePoint(times[prev]).time_s
        # The official SceneAggregator has a strict positive and < 0.55 interval requirement.
        if native.get(next_) == prev and 0 < dt < 0.55 and round(dt / bank.score.sampling.interval_length) >= 1:
            accepted.append(row | {"time_prev_us": times[prev], "time_next_us": times[next_]})
    return accepted


def verify_panel(root, workers, locations):
    """Freeze official time-adjacent pairs before reading or simulating any proposed action."""
    path = root / "verified-panel.json"
    if path.is_file():
        return path
    started = monotonic()
    buckets, groups = nominate()
    limits = {"train": 768, "holdout": 256}
    candidates = [row | {"partition": phase} for phase in groups
                  for row in draw(buckets, groups[phase], limits[phase] + 48)]
    tokens = dict.fromkeys(r[f"token_{side}"] for r in candidates for side in ("prev", "next"))
    with ProcessPoolExecutor(max_workers=min(workers, 12), mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize) as pool:
        times = dict(pool.map(native_time, [(t, locations[t]) for t in tokens], chunksize=8))
    initialize()
    admitted = filter_adjacent(candidates, times)
    pools = {phase: [r for r in admitted if r["partition"] == phase] for phase in groups}
    if any(len(available) < limits[phase] for phase, available in pools.items()):
        raise ValueError("Too few official adjacencies in the original scoring-independent candidate order")
    nominated = bank.score.read(root / "panel.json")
    selected = [row for phase in groups for row in pools[phase][:limits[phase]]]
    accepted = {(r["token_prev"], r["token_next"]) for r in admitted}
    rejected = [r | {"time_prev_us": times[r["token_prev"]], "time_next_us": times[r["token_next"]]}
                for r in candidates if (r["token_prev"], r["token_next"]) not in accepted]
    manifest = nominated | {"scope": "TRAIN-20k minus TRAIN-4k; same-log consecutive original and official native intervals",
                            "pairs": selected, "nominated_panel_sha256": bank.score.digest(root / "panel.json"),
                            "time_phase": "official original-frame mapping and strict SceneAggregator time bounds",
                            "time_candidates": len(candidates), "time_candidates_rejected": rejected}
    bank.score.dump(path, manifest)
    print(f"{root.name}: froze {len(selected)} native adjacent pairs; {len(rejected)} timing rejects "
          f"among {len(candidates)} nominees in {monotonic() - started:.1f}s", flush=True)
    return path


def generate(name, workers):
    from math import ceil

    start = monotonic()
    root = ROOT / name
    paths, _, _ = bank.score.population("TRAIN", VERSION)
    manifest_path = root / "panel.json"
    if not 1 <= workers <= 24 or binding() != bank.score.read(manifest_path)["source_sha256"]:
        raise ValueError("Incorrect worker count or changed source identity")
    if name == "train-1024":
        manifest_path = verify_panel(root, workers, paths)
    manifest = bank.score.read(manifest_path)
    if binding() != manifest["source_sha256"]:
        raise ValueError("Accepted panel does not bind the source code and data")
    rows = manifest["pairs"]
    if name == "train-1024" and (manifest["nominated_panel_sha256"] != bank.score.digest(root / "panel.json") or
            [r["partition"] for r in rows] != ["train"] * 768 + ["holdout"] * 256):
        raise ValueError("Native time-validated panel does not match the frozen quotas")
    labels = CleanLabels(SOURCE_LABELS, verify_hashes=True)
    if labels.metric_names != V2_FIELDS or labels.proof["coverage"] != 20000 or labels.seal["split"] != "TRAIN":
        raise ValueError("Expected frozen TRAIN-only labels in official v2.2 column order")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        for side in ("prev", "next"):
            token = row[f"token_{side}"]
            j = row[f"idx_{side}20k"]
            if j < 4000 or labels.tokens[j] != token or row["log_name"] != paths[token][0]:
                raise ValueError("Mismatch between selected TRAIN pair and frozen menu")
        groups[row["log_name"]].append((i, row))
    tasks = []
    for group in groups.values():
        tokens = dict.fromkeys(r[f"token_{side}"] for _, r in group for side in ("prev", "next"))
        tasks.append((group, {t: paths[t] for t in tokens}, {t: labels[t][0] for t in tokens}, {t: labels[t][1] for t in tokens}))
    results = [None] * len(rows)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=initialize) as pool:
        for i, group in enumerate(pool.map(process_log, tasks), 1):
            for xy, outcome in group:
                results[xy] = outcome
            if i % max(1, ceil(len(tasks) / 10)) == 0 or i == len(tasks):
                print(f"{name}: completed {i}/{len(tasks)} log groups", flush=True)
    if any(outcome is None for outcome in results):
        raise ValueError("Missing verified TRAIN pair")
    initialize()
    validate_mapping(rows, results)
    build_export(root, manifest_path, rows, results, labels, monotonic() - start)


def validate_mapping(rows, results):
    times = {}
    for row, result in zip(rows, results, strict=True):
        for side, time_us in zip(("prev", "next"), result["time_us"], strict=True):
            token = row[f"token_{side}"]
            if times.setdefault(token, time_us) != time_us or row.get(f"time_{side}_us", time_us) != time_us:
                raise ValueError("Metric cache timestamps differed from the frozen adjacency metadata")
    if len(filter_adjacent(rows, times)) != len(rows):
        raise ValueError("Selected pairs differ from the official same-log current-to-previous mapping")


def build_export(root, manifest_path, rows, results, labels, elapsed):
    fields = ("token_prev", "token_next", "session", "log_name", "partition", "idx_prev20k", "idx_next20k", "frame_prev", "frame_next")
    arrays = {key: np.asarray([r[key] for r in rows]) for key in fields}
    for side in ("prev", "next"):
        j = arrays[f"idx_{side}20k"]
        arrays[f"ids_{side}"] = labels.candidate_ids[j]
        arrays[f"metrics_{side}"] = labels.metrics[j]
    for key in ("ec", "gap_seconds", "overlap_steps", "time_us", "initial_prev", "initial_next"):
        arrays[key] = np.asarray([r[key] for r in results])
    for side in ("prev", "next"):
        single = arrays[f"metrics_{side}"]
        np.testing.assert_allclose(score_with_comfort(single, np.nan), single[..., -1], rtol=0, atol=1e-14)
    thresholds = results[0]["thresholds"]
    if any(result["thresholds"] != thresholds for result in results):
        raise ValueError("EC thresholds changed between workers")
    arrays.update(metrics_names=V2_FIELDS, thresholds=thresholds, threshold_features=FEATURES,
                  gate_fields=GATES, weighted_fields=(*WEIGHTED, "two_frame_extended_comfort"),
                  weights=(*WEIGHTED.values(), EC_WEIGHT), source_label_version=VERSION,
                  command_interval=bank.INTERVAL, simulation_interval=0.1, simulation_state_count=41)
    path = root / "pairs.npz"
    bank.save_npz(path, **arrays)
    sessions = [set(arrays["session"][arrays["partition"] == side]) for side in ("train", "holdout")]
    if sessions[0] & sessions[1]:
        raise ValueError("TRAIN-pilot holdout recordings are not isolated")
    proof = {"status": "PASS", "pairs": len(rows), "official_mapped_pairs": len(rows),
             "partitions": {key: {"pairs": int(np.count_nonzero(arrays["partition"] == key)), "source_recordings": len(bucket)}
                            for key, bucket in zip(("train", "holdout"), sessions, strict=True)},
             "distinct_tokens": len(set(arrays["token_prev"]) | set(arrays["token_next"])),
             "panel_sha256": bank.score.digest(manifest_path), "archive_sha256": bank.score.digest(path),
             "ec_axis_order": ["pair", "prev_action", "next_action"], "dtype": str(arrays["ec"].dtype),
             "thresholds": dict(zip(FEATURES, thresholds, strict=True)), "start_gap_us_counts": {
                 str(int(us)): int(count) for us, count in zip(*np.unique(np.diff(arrays["time_us"], axis=1), return_counts=True), strict=True)},
             "official_matrix_cells_checked": sum(r["official_matrix_cells_checked"] for r in results),
             "independent_ec_and_score_pairs": len(rows), "max_official_score_error": max(r["max_official_score_error"] for r in results),
             "max_official_state_error": max(r["max_official_state_error"] for r in results),
             "max_official_metric_error": max(r["max_official_metric_error"] for r in results),
             "singleton_state_tolerances": {"xy_m": 1e-8, "other": 1e-10},
             "elapsed_seconds": elapsed, "one_stage_frame_receiving_ec": "next", "source": str(SOURCE_LABELS)}
    bank.score.dump(root / "complete.json", proof)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    bank.score.dump(EVIDENCE / f"{root.name}-acceptance.json", proof)
    print(proof, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("prepare")
    run = phases.add_parser("generate")
    run.add_argument("--panel", choices=("smoke", "train-1024"), required=True)
    run.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        generate(args.panel, args.workers)
