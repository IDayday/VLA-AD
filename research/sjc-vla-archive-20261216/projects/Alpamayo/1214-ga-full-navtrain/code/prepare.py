"""Build Edge inputs for every official NAVTRAIN token."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import random

import numpy as np

from assets import BATCH4, ROOT, V1_TRAIN_CACHE, V2_RUN, read, sha, write


INDEX = ROOT / "work/index"
LABELS = ROOT / "work/data/TRAIN"
CONFIG = V2_RUN / "vendor/navsim_v2/navsim/planning/script/config/common/train_test_split/scene_filter"
CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0", "CAM_L2", "CAM_R2")
CAMERA_FIELDS = ("cam_intrinsic", "sensor2lidar_rotation", "distortion")
SECONDARY_SENSOR_ROOT = Path("/mnt/data/navsim/trainval_full_sensor_blobs/trainval")
V2_CACHE = V2_RUN / "metric_cache_v2"


def official_tokens(split):
    source = (CONFIG / f"{split}.yaml").read_text()
    rows = [line[4:].strip("' ") for line in source.split("\ntokens:\n")[1].splitlines()
            if line.startswith("  - ")]
    assert len(rows) == len(set(rows))
    return set(rows)


def local_poses(poses, origin):
    delta = poses - origin
    cos, sin = np.cos(origin[2]), np.sin(origin[2])
    delta[:, :2] = delta[:, :2] @ np.array([[cos, -sin], [sin, cos]])
    delta[:, 2] = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
    return delta.astype(np.float32)


def prepare_log(rows):
    first = rows[0]
    log = first["log_name"]
    with open(first["raw_path"], "rb") as handle:
        frames = pickle.load(handle)
    rotations = np.asarray([f["ego2global_rotation"] for f in frames], dtype=np.float64)
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    w, x, y, z = rotations.T
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    poses = np.column_stack((np.asarray([f["ego2global_translation"][:2] for f in frames]), yaw))
    time = np.asarray([f["timestamp"] for f in frames], dtype=np.int64)
    paths = {}
    labels, views, inputs = {}, {}, {}
    issues = []
    missing_caches = []
    intervals = Counter()
    sensor_root = Path(first["sensor_root"])
    for row in rows:
        token, index = row["token"], row["frame_index"]
        now = frames[index]
        assert log == row["log_name"] and now["token"] == token
        if index < 3 or index + 10 >= len(frames) or not now["roadblock_ids"]:
            issues.append((token, "official_window_or_route", index))
            continue
        dt = np.diff(time[index-3:index+9])
        intervals.update((int(value),) for value in dt if value < 400000 or value > 600000)
        command = np.asarray(now["driving_command"])
        ego = [0., 0., 0., *map(float, now["ego_dynamic_state"]), *map(float, command)]
        if command.shape != (4,) or np.count_nonzero(command) != 1 or sum(command) != 1 or len(ego) != 11:
            issues.append((token, "ego_or_command", index))
            continue
        inputs[index] = (local_poses(poses[index-3:index+1], poses[index]), int(command.argmax()))
        future = local_poses(poses[index+1:index+9], poses[index])
        if not all(np.isfinite(array).all() for array in (inputs[index][0], ego, future)):
            issues.append((token, "nonfinite_pose_or_dynamics", index))
            continue
        labels[str(index)] = dict(token=token, ego=ego, future=future.tolist())
        for offset in range(index-3, index+1):
            if offset not in views:
                views[offset] = {}
            for camera in CAMERAS if offset != index-3 else ("CAM_F0",):
                if camera in views[offset]:
                    continue
                item = frames[offset]["cams"][camera]
                rel = Path(item["data_path"])
                key = str(rel)
                if key not in paths:
                    source = sensor_root / rel
                    if not source.is_file():
                        source = SECONDARY_SENSOR_ROOT / rel
                    paths[key] = str(source) if source.is_file() else None
                if paths[key] is None:
                    issues.append((token, "image_missing", key))
                    continue
                calibration = np.concatenate([np.asarray(item[name]).ravel() for name in CAMERA_FIELDS])
                if not np.isfinite(calibration).all() or calibration.size < 18:
                    issues.append((token, "invalid_calibration", key))
                    continue
                views[offset][camera] = (paths[key], tuple(calibration))
        for version, cache in ((1, V1_TRAIN_CACHE), (2, V2_CACHE)):
            dest = cache / log / "unknown" / token / "metric_cache.pkl"
            if not dest.is_file():
                missing_caches.append((version, token, log, index, row["raw_path"]))
    target = INDEX / f"{log}.inputs.pkl"
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump((str(sensor_root), views, inputs), handle, protocol=5)
    tmp.replace(target)
    write(LABELS / f"{log}.json", labels)
    return len(labels), issues, missing_caches, dict((str(k[0]), v) for k, v in intervals.items())


def main(workers):
    train = official_tokens("navtrain")
    test = official_tokens("navtest")
    digest = hashlib.sha256(("\n".join(sorted(train)) + "\n").encode()).hexdigest()
    assert (len(train), len(test), len(train & test), digest) == (
        103288, 12146, 0, "5614a8a32a7030bda7cc71696e085f59116df442ba6c0b2604bb0649fea7f083")
    index = read(V2_RUN / "resources/DATA.json")
    by_token = {r["token"]: r for r in index["rows"] if r["token"] in train}
    assert set(by_token) == train
    test_index = BATCH4 / "selection/index/TEST.json"
    assert {row[0] for row in read(test_index)} == test
    groups = defaultdict(list)
    rows = []
    for token in sorted(train):
        row = by_token[token]
        groups[row["log_name"]].append(row)
        rows.append((token, row["log_name"], row["frame_index"]))
    old = {row[0] for row in read(BATCH4 / "work/index/TRAIN.json")}
    new = [row for row in rows if row[0] not in old]
    assert len(new) == 19063
    LABELS.mkdir(parents=True, exist_ok=True)
    INDEX.mkdir(parents=True, exist_ok=True)
    count = 0
    issues, caches, intervals = [], [], Counter()
    with ProcessPoolExecutor(workers) as pool:
        for pos, (n, bad, missing, gaps) in enumerate(pool.map(prepare_log, groups.values()), 1):
            count += n
            issues.extend(bad)
            caches.extend(missing)
            intervals.update(gaps)
            if pos % 50 == 0:
                print(pos, len(groups), count, len(issues), len(caches), flush=True)
    write(INDEX / "TRAIN.json", rows)
    write(ROOT / "work/data/smoke-TRAIN.json", random.Random(2).sample(new, 760))
    write(ROOT / "records/input-issues.json", issues)
    write(ROOT / "records/missing-caches.json", caches)
    write(ROOT / "records/data-prepared.json", dict(
        status="PASS" if count == len(rows) and not issues else "FAIL", rows=count,
        official_token_sha256=digest, manifest_sha256=sha(INDEX / "TRAIN.json"),
        logs=len(groups), missing_caches=dict(Counter(c[0] for c in caches)),
        issue_counts=dict(Counter(i[1] for i in issues)), non_nominal_intervals=dict(intervals),
        navtest_overlap=0,
    ))
    print(read(ROOT / "records/data-prepared.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(len(os.sched_getaffinity(0)), 24))
    main(parser.parse_args().workers)
