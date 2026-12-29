"""Fit native Edge controls to replayed supervision, then genuinely resimulate.

Consumes only completed state chunks. Newly parameterized trajectories receive
new V1 feedback and independent semantics; old scores are never carried over.
All controls, scene joins and trajectories stay private. No learned scorer.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import fcntl
import json
import lzma
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

from review39 import atomic

_context = None


@lru_cache(maxsize=32)
def inputs(path):
    legacy = os.environ.get("R39_LEGACY_DATA_ROOT", "").rstrip("/")
    if legacy and path.startswith(legacy + "/") and os.environ.get("R39_DATA_ROOT"):
        path = os.environ["R39_DATA_ROOT"].rstrip("/") + path[len(legacy):]
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def rotations(yaw):
    result = np.zeros((*yaw.shape, 3, 3), np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    result[..., 0, 0] = result[..., 1, 1] = c
    result[..., 1, 0], result[..., 0, 1], result[..., 2, 2] = s, -s, 1.
    return result


def history(args, row, observation):
    # Reuse SJC's tiny observation packs; do not load old VLM feature tensors.
    _, _, observations = inputs(str(args.observation_packs / (row["log"] + ".inputs.pkl")))
    current = observation["frame_index"]
    if current in observations:
        poses = np.asarray(observations[current][0], dtype=np.float32)
    else:
        # These are previously omitted 6.4-second windows with usable 4-second
        # supervision. Read their existing raw log, never create new images.
        frames = inputs(observation["raw_path"])
        values = []
        for frame in frames[current - 3:current + 1]:
            q = np.asarray(frame["ego2global_rotation"], dtype=float)
            w, x, y, z = q / np.linalg.norm(q)
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            values.append([*frame["ego2global_translation"][:2], yaw])
        poses = np.asarray(values)
        origin = poses[-1].copy()
        c, s = np.cos(origin[2]), np.sin(origin[2])
        poses[:, :2] = (poses[:, :2] - origin[:2]) @ np.array([[c, -s], [s, c]])
        poses[:, 2] = np.unwrap(poses[:, 2] - origin[2])
    times = np.arange(-3, 1) * .5
    sample_times = np.arange(-19, 1) * .1
    # The native historical token convention needs 20 entries. Only the absent
    # early past is held at its first observation; NEVER extrapolate futures.
    xyz = np.zeros((20, 3), np.float32)
    xyz[:, :2] = np.column_stack([np.interp(sample_times, times, poses[:, j]) for j in range(2)])
    yaw = np.interp(sample_times, times, np.unwrap(poses[:, 2]))
    return xyz, rotations(yaw)


def init(args):
    global _context
    # Reuse optional pure-Python Edge dependencies after the established NAVSIM
    # environment, without replacing its torch/numpy or changing a shared env.
    if os.environ.get("R39_EXTRA_SITE"):
        sys.path.append(os.environ["R39_EXTRA_SITE"])
    import torch
    from hydra.utils import instantiate
    import tracking19
    import semantic
    torch.set_num_threads(1)
    tracking19.init()
    configuration = json.loads((args.model / "config.json").read_text())["expert_config"]["action_space_cfg"]
    configuration["n_waypoints"] = 40
    space = instantiate(configuration)
    rows = json.loads((args.bank / "meta/train103.json").read_text())
    roster = json.loads((args.out / "private/rosters/train.json").read_text())
    roster += json.loads((args.out / "private/rosters/val.json").read_text())
    observations = {int(row["row"]): row for row in roster}
    _context = args, torch, tracking19, semantic, space, rows, observations


def work(part):
    args, torch, tr, semantic, space, rows, observations = _context
    from states39 import semantics
    event = args.out / "public/control-parts" / f"part-{part:04d}.json"
    if event.exists():
        return json.loads(event.read_text())
    with np.load(args.out / "private/states" / f"part-{part:04d}.npz", allow_pickle=False) as archive:
        source = {key: archive[key] for key in ("row", "group", "world", "historical_split")}
    collected = {k: [] for k in ("row", "group", "historical_split", "action", "future_xyz", "future_rot",
                                  "history_xyz", "history_rot", "score", "longitudinal", "topology",
                                  "lane_observed", "turn_observed")}
    destination = args.out / "private/controls" / f"part-{part:04d}.npz"
    covered = set()
    previous = args.out / "public/control-partial" / event.name
    if destination.exists() and previous.exists():
        with np.load(destination, allow_pickle=False) as saved:
            for key in collected:
                if key in saved:
                    collected[key].append(saved[key])
            if "row" in saved:
                covered = set(saved["row"].tolist())
    failures = []
    count = dict(scenes=0, trajectories=0, simulator_batches=0, simulator_proposals=0,
                 candidate_trajectories=0, gt_trajectories=0, native_physical_pass=0,
                 maximum_fit_error_sum_m=0., lane_permission_unknown=0)
    if covered:
        old_counts = json.loads(previous.read_text())
        count.update({key: old_counts[key] for key in count})
    for index in np.unique(source["row"]):
        if int(index) in covered:
            continue
        select = source["row"] == index
        states = source["world"][select]
        row = rows[int(index)]
        try:
            hist_xyz, hist_rot = history(args, row, observations[int(index)])
            start = states[0, 0, :3].astype(float)
            c, s = np.cos(start[2]), np.sin(start[2])
            xy = (states[:, 1:, :2] - start[:2]) @ np.array([[c, -s], [s, c]])
            xyz = np.zeros((len(states), 40, 3), np.float32)
            xyz[..., :2] = xy
            rot = rotations(states[:, 1:, 2] - start[2])
            h = torch.from_numpy(np.repeat(hist_xyz[None], len(states), axis=0))
            hr = torch.from_numpy(np.repeat(hist_rot[None], len(states), axis=0))
            with torch.no_grad():
                action = space.traj_to_action(h, hr, torch.from_numpy(xyz), torch.from_numpy(rot)).float()
                decoded_xyz, decoded_rot = space.action_to_traj(action, h, hr)
            decoded_xyz, decoded_rot = decoded_xyz.numpy(), decoded_rot.numpy()
            yaw = np.arctan2(decoded_rot[..., 1, 0], decoded_rot[..., 0, 0])
            trajectory = np.concatenate((decoded_xyz[..., :2], yaw[..., None]), axis=-1)[:, 4::5]
            path = args.metrics / row["log"] / "unknown" / row["token"] / "metric_cache.pkl"
            with lzma.open(path, "rb") as stream:
                cache = pickle.load(stream)
            measurements = tr.pdm_score_batch_same_cache(cache, trajectory, tr.sampling, tr.sim,
                                                         tr.scorer, use_exact_array_conversion=False)
            scores = np.array([[m.score, m.no_at_fault_collisions, m.drivable_area_compliance,
                                m.ego_progress, m.time_to_collision_within_bound, m.comfort,
                                m.driving_direction_compliance] for m in measurements], np.float32)
            records = [semantics(cache, state, semantic) for state in tr.sim.latest[1:]]
        except Exception as error:
            failures.append(dict(row=int(index), error=type(error).__name__, message=str(error)[:1500]))
            continue
        n = len(states)
        groups = source["group"][select]
        count["scenes"] += 1
        count["trajectories"] += n
        count["simulator_batches"] += 1
        count["simulator_proposals"] += n + 1
        count["candidate_trajectories"] += int((groups >= 0).sum())
        count["gt_trajectories"] += int((groups == -1).sum())
        count["native_physical_pass"] += int((scores[:, [1, 2, 4, 5, 6]] >= 1 - 1e-7).all(1).sum())
        count["maximum_fit_error_sum_m"] += float(np.linalg.norm(decoded_xyz[..., :2] - xyz[..., :2], axis=-1).max(1).sum())
        lanes = np.array([record[2] for record in records], dtype=np.int8)
        count["lane_permission_unknown"] += int(np.isin(lanes, [-1, 1]).sum())
        values = dict(row=source["row"][select], group=groups,
                      historical_split=source["historical_split"][select], action=action.numpy(),
                      future_xyz=decoded_xyz, future_rot=decoded_rot,
                      history_xyz=h.numpy(), history_rot=hr.numpy(), score=scores,
                      longitudinal=np.stack([record[0] for record in records]),
                      topology=np.array([record[1] for record in records], np.int8), lane_observed=lanes,
                      turn_observed=np.array([record[3] for record in records], np.int8))
        for key, value in values.items():
            collected[key].append(value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{key: np.concatenate(value) for key, value in collected.items() if value})
    temporary.replace(destination)
    atomic(args.out / "private/control-failures" / event.name, failures)
    result = dict(part=part, failed_scenes=len(failures), **count,
                  status="completed" if not failures else "partial")
    atomic(event if not failures else args.out / "public/control-partial" / event.name, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("out", "bank", "model", "metrics", "observation-packs"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--parts", type=int, default=807)
    args = parser.parse_args()
    retry_at = {}
    running = {}
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args,)) as pool:
        while True:
            completed = args.out / "public/control-parts"
            if all((completed / f"part-{part:04d}.json").exists() for part in range(args.parts)):
                print("CONTROL_REPLAY_COMPLETED", flush=True)
                return
            for future, part in list(running.items()):
                if not future.done():
                    continue
                del running[future]
                try:
                    result = future.result()
                    print("CONTROL_PART", part, json.dumps(result), flush=True)
                except Exception as error:
                    atomic(args.out / "private/control-task-errors" / f"part-{part:04d}.json",
                           dict(error=type(error).__name__, message=str(error)))
                    print("CONTROL_TASK_ERROR", part, type(error).__name__, flush=True)
                retry_at[part] = time.monotonic() + 120
            active = set(running.values())
            for part in range(args.parts):
                name = f"part-{part:04d}.json"
                if (len(running) >= args.workers or part in active or (completed / name).exists()
                        or not (args.out / "public/state-parts" / name).exists()
                        or time.monotonic() < retry_at.get(part, 0)):
                    continue
                running[pool.submit(work, part)] = part
            time.sleep(5)


if __name__ == "__main__":
    os.umask(0o077)
    with (Path(os.environ["OUT39"]) / "private/controls.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
