"""Generate exact single-submission counterfactual labels for an independent TRAIN codebook."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import fcntl
from itertools import islice
import multiprocessing
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import clean_bank as bank
from clean_bank import score
import numpy as np


V2_FIELDS = (*score.SUPRIM_METRICS, "score_no_ec")


def initialize(version, split, vocabulary):
    global poses
    score.initialize(version, split, bank.INTERVAL, bank.ROOT / "runtime")
    with np.load(vocabulary, allow_pickle=False) as source:
        poses = source["poses"].astype(np.float64)
    if poses.shape != (bank.CLUSTERS, 8, 3) or not np.isfinite(poses).all():
        raise ValueError("Cannot bind the requested TRAIN codebook")


def vectorized_labels(cache, actions, version):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex as M, WeightedMetricIndex as W

    ego = cache.ego_state

    def sampled(traj):
        return get_trajectory_as_array(traj, score.sampling, ego.time_point)

    commands = [sampled(transform_trajectory(Trajectory(poses[i], score.trajectory_sampling), ego)) for i in actions]
    human_filter = False
    if version == "v2.2":
        from navsim.common.enums import SceneFrameType

        human_filter = score.scorer._config.human_penalty_filter and cache.scene_type == SceneFrameType.ORIGINAL
    states = np.stack([sampled(cache.trajectory), *commands] + (
        [sampled(transform_trajectory(cache.human_trajectory, ego))] if human_filter else []))
    simulated = score.simulator.simulate_proposals(states, ego)
    primary = simulated[:-1] if human_filter else simulated
    features = (cache.observation, cache.centerline, cache.route_lane_ids, cache.drivable_area_map)
    prior = ()
    if version == "v2.2":
        tracks = score.traffic.simulate_environment(primary[1], cache)
        prior = (cache.map_parameters, tracks, cache.past_human_trajectory)
    score.scorer.score_proposals(primary, *features, *prior)
    finite = score.scorer._progress_raw.copy()
    multi = score.scorer._multi_metrics.copy()
    weighted = score.scorer._weighted_metrics.copy()[:, 1:]
    weights = score.scorer._config.weighted_metrics_array.copy()
    gate = multi.prod(axis=0)
    masked = finite * gate
    denom = np.maximum(masked[0], masked[1:])
    threshold = score.scorer._config.progress_distance_threshold
    if version == "v1.1":
        progress = (gate[1:] != 0).astype(np.float64)
        np.divide(masked[1:], denom, out=progress, where=denom > threshold)
        weighted[W.PROGRESS] = progress
        final = gate[1:] * (weighted * weights[:, None]).sum(axis=0) / weights.sum()
        return np.stack((multi[M.NO_COLLISION, 1:], multi[M.DRIVABLE_AREA, 1:], progress,
                         weighted[W.TTC], weighted[W.COMFORTABLE], weighted[W.DRIVING_DIRECTION], final), axis=-1)

    progress = np.ones_like(denom)
    np.divide(finite[1:], denom, out=progress, where=denom > threshold)
    weighted[W.PROGRESS] = np.clip(progress, 0, 1)
    mult_columns = (("no_at_fault_collisions", M.NO_COLLISION), ("drivable_area_compliance", M.DRIVABLE_AREA),
                    ("driving_direction_compliance", M.DRIVING_DIRECTION),
                    ("traffic_light_compliance", M.TRAFFIC_LIGHT_COMPLIANCE))
    weighted_columns = (("ego_progress", W.PROGRESS), ("time_to_collision_within_bound", W.TTC),
                        ("lane_keeping", W.LANE_KEEPING), ("history_comfort", W.HISTORY_COMFORT))
    if human_filter:
        human_states = simulated[-1:]
        tracks = score.traffic.simulate_environment(human_states[0], cache)
        human = score.scorer.score_proposals(human_states, *features, cache.map_parameters, tracks)[0].iloc[0]
        for name, i in mult_columns:
            if human[name] == 0:
                multi[i, 1:] = 1.0
        for name, i in weighted_columns:
            if human[name] == 0:
                weighted[i] = 1.0
    values = {name: multi[i, 1:] for name, i in mult_columns}
    values.update({name: weighted[i] for name, i in weighted_columns})
    weights[W.TWO_FRAME_EXTENDED_COMFORT] = 0
    gates = multi[:, 1:].prod(axis=0)
    values["score_no_ec"] = gates * ((weights[:, None] * weighted).sum(axis=0) / weights.sum())
    return np.stack([values[name] for name in V2_FIELDS], axis=-1)


def native_labels(cache, action, version, split, log, token):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as W

    row = score.score_plan(cache, poses[action], version, split, log, token)
    fields = score.V1_FIELDS
    if version == "v2.2":
        weights = row["weighted_metrics_array"].copy()
        weights[W.TWO_FRAME_EXTENDED_COMFORT] = 0
        row["score_no_ec"] = row["multiplicative_metrics_prod"] * (weights * row["weighted_metrics"]).sum() / weights.sum()
        fields = V2_FIELDS
    return np.asarray([row[name] for name in fields], dtype=np.float64)


def score_block(rows, version, split, verify):
    start = monotonic()
    lease = dense_seconds = checked_seconds = 0.0
    max_error = 0.0
    checks = []
    values = []
    for token, (log, path), ids in rows:
        tick = monotonic()
        cache = score.load_cache(path)
        score.verify_cache_identity(cache, version, log, token)
        lease += monotonic() - tick
        tick = monotonic()
        metrics = vectorized_labels(cache, ids, version)
        dense_seconds += monotonic() - tick
        if metrics.shape != (bank.K, len(V2_FIELDS if version == "v2.2" else score.V1_FIELDS)) or not np.isfinite(metrics).all() or (metrics < 0).any() or (metrics > 1).any():
            raise ValueError(f"Invalid candidate labels at {token}")
        values.append(metrics)
        start_check = monotonic()
        chosen = np.random.default_rng(int.from_bytes(bank.hash_key(token)[:8], "little")).choice(bank.K, verify, replace=False)
        if verify:
            independently = score.load_cache(path)
            observed = np.stack([native_labels(independently, ids[i], version, split, log, token) for i in chosen])
            np.testing.assert_allclose(metrics[chosen], observed, rtol=0, atol=1e-10, err_msg=token)
            max_error = max(max_error, float(np.abs(metrics[chosen] - observed).max()))
            checks.append({"token": token, "candidate_ids": ids[chosen].tolist(), "max_abs_error": float(np.abs(metrics[chosen] - observed).max())})
        checked_seconds += monotonic() - start_check
    return np.stack(values), {"elapsed_seconds": monotonic() - start, "cache_seconds": lease, "packed_scoring_seconds": dense_seconds,
                              "verification_seconds": checked_seconds, "native_verified": verify * len(rows), "max_abs_error": max_error,
                              "checks": checks}


def paths(output, offset):
    return output / f"block-{offset:06d}.npz", output / f"block-{offset:06d}.json"


def accepted(output, offset, tokens, seal_sha):
    archive, receipt = paths(output, offset)
    if not receipt.is_file():
        return None
    meta = score.read(receipt)
    if meta["seal_sha256"] != seal_sha or meta["tokens"] != tokens or meta["sha256"] != score.digest(archive):
        raise ValueError(f"Invalid checkpoint {receipt}")
    return meta


def run(a, rows, split, seal_sha):
    queue = [(offset, rows[offset:offset + a.block]) for offset in range(0, len(rows), a.block)]
    done = []
    pending = []
    for item in queue:
        offset, sub = item
        result = accepted(a.output, offset, [r[0] for r in sub], seal_sha)
        if result is None:
            pending.append(item)
        else:
            done.append(result)

    def save(item, result):
        offset, chunk = item
        tokens = [r[0] for r in chunk]
        archive, receipt = paths(a.output, offset)
        values, stats = result
        names = V2_FIELDS if a.version == "v2.2" else score.V1_FIELDS
        bank.save_npz(archive, token=tokens, candidate_ids=np.stack([r[2] for r in chunk]), metrics=values, metric_names=names)
        record = {"tokens": tokens, "seal_sha256": seal_sha, "sha256": score.digest(archive), **stats}
        score.dump(receipt, record)
        done.append(record)
        coverage = sum(len(x["tokens"]) for x in done)
        score.dump(a.output / "progress.json", {"tokens": coverage, "total": len(rows), "candidate_count": bank.K})
        if coverage % (a.block * 4) == 0 or coverage == len(rows):
            print(f"{split} {coverage}/{len(rows)} scenes, {bank.K * coverage} native candidate labels", flush=True)

    initializer = (a.version, split, bank.ROOT / "BANK.npz")
    if a.workers == 1:
        initialize(*initializer)
        for item in pending:
            save(item, score_block(item[1], a.version, split, a.verify))
    elif pending:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=initializer) as pool:
            remaining = iter(pending)
            tasks = {pool.submit(score_block, item[1], a.version, split, a.verify): item for item in islice(remaining, 2 * a.workers)}
            while tasks:
                ready, _ = wait(tasks, return_when=FIRST_COMPLETED)
                for future in ready:
                    save(tasks.pop(future), future.result())
                    item = next(remaining, None)
                    if item is not None:
                        tasks[pool.submit(score_block, item[1], a.version, split, a.verify)] = item
    return done


def index_output(output, rows, block, version, seal_sha):
    """Expose complete per-scene rows as contiguous mmap-friendly label files."""
    n = len(rows)
    names = V2_FIELDS if version == "v2.2" else score.V1_FIELDS
    shapes = {"token": ((n,), "<U16"), "candidate_ids": ((n, bank.K), np.int16),
              "metrics": ((n, bank.K, len(names)), np.float64)}
    temporary = {name: output / f".{name}.{uuid4().hex}.npy" for name in shapes}
    arrays = {name: np.lib.format.open_memmap(temporary[name], mode="w+", dtype=dtype, shape=shape)
              for name, (shape, dtype) in shapes.items()}
    try:
        for offset in range(0, n, block):
            expected = [r[0] for r in rows[offset:offset + block]]
            if not accepted(output, offset, expected, seal_sha):
                raise ValueError("Full supervised split requires every accepted block")
            archive, _ = paths(output, offset)
            with np.load(archive, allow_pickle=False) as data:
                if data["token"].tolist() != expected or tuple(data["metric_names"].tolist()) != names:
                    raise ValueError(f"Incorrect label block at {archive}")
                for name, arr in arrays.items():
                    arr[offset:offset + len(expected)] = data[name]
        for name, arr in arrays.items():
            arr.flush()
            temporary[name].replace(output / f"{name}.npy")
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)
    return {name: {"path": f"{name}.npy", "shape": shape, "sha256": score.digest(output/f"{name}.npy")}
            for name, (shape, _) in shapes.items()}


def main(a):
    if (not 0 <= a.verify <= bank.K or a.workers < 1 or a.block < 1 or
            not a.output.resolve().is_relative_to(bank.ROOT)):
        raise ValueError("Invalid worker, independent verification, or output parameters")
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = score.read(a.panel)
    tokens, split = manifest["tokens"], manifest["split"]
    if split not in ("TRAIN", "TUNE"):
        raise ValueError("Only NAVTRAIN can produce counterfactual supervision")
    catalogue, _, _ = score.population(split, a.version)
    choices = bank.ROOT / f"{split}-candidates.npz"
    with np.load(choices, allow_pickle=False) as source:
        indices = {t: i for i,t in enumerate(source["token"].tolist())}
        group = source["candidate_ids"][[indices[t] for t in tokens]]
    if not tokens or len(tokens) != len(set(tokens)) or (set(tokens) - catalogue.keys()) or group.shape != (len(tokens), bank.K):
        raise ValueError("Mismatched panel and candidate row binding")
    if (group < 0).any() or (group >= bank.CLUSTERS).any() or (np.diff(np.sort(group, axis=1), axis=1) == 0).any():
        raise ValueError("Candidate IDs must be unique, physical actions per scene")
    rows = [(token, catalogue[token], ids) for token, ids in zip(tokens, group, strict=True)]
    codebook = bank.ROOT / "BANK.npz"
    identity = {"version": a.version, "split": split, "panel": str(a.panel.resolve()), "panel_sha256": score.digest(a.panel),
                "codebook_sha256": score.digest(codebook), "candidates_sha256": score.digest(choices),
                "source": {str(p): score.digest(p) for p in (Path(__file__), Path(bank.__file__), Path(score.__file__))},
                "block": a.block, "verify": a.verify, "interval": bank.INTERVAL}
    path = a.output / "seal.json"
    start = monotonic()
    with (a.output / "run.lock").open("a") as process:
        fcntl.flock(process, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() and score.read(path) != identity:
            raise ValueError("Label output already binds different source or candidate selection")
        score.dump(path, identity)
        seal = score.digest(path)
        for attempt in range(3):
            try:
                done = run(a, rows, split, seal)
                break
            except Exception as error:
                transient = isinstance(error, BrokenProcessPool) or (isinstance(error, OSError) and error.errno in score.IO_ERRORS)
                if not transient or attempt == 2:
                    raise
                print(f"Retrying from verified blocks: {type(error).__name__}", flush=True)
                sleep(attempt + 1)
        files = index_output(a.output, rows, a.block, a.version, seal)
        complete = {"coverage": len(tokens), "candidate_count": bank.K, "split": split, "version": a.version,
                    "seal_sha256": seal, "elapsed_seconds": monotonic() - start, "workers": a.workers,
                    "metrics": V2_FIELDS if a.version == "v2.2" else score.V1_FIELDS,
                    "files": files,
                    "blocks": len(done), "native_verified": sum(r["native_verified"] for r in done),
                    "max_native_error": max(r["max_abs_error"] for r in done),
                    "simulator_worker_seconds": sum(r["packed_scoring_seconds"] for r in done),
                    "decode_worker_seconds": sum(r["cache_seconds"] for r in done),
                    "independent_worker_seconds": sum(r["verification_seconds"] for r in done)}
        score.dump(a.output / "complete.json", complete)
        print(complete, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1.1", "v2.2"), default="v2.2")
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--block", type=int, default=16)
    main(parser.parse_args())
