"""Candidate-level collision, TTC, and map proxies from causal scene geometry."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle
from time import monotonic

import numpy as np
from numba import njit

from risk_map import CELL_M, LIMIT_M, RASTER_ROOT, load_raster

TASK = Path(__file__).resolve().parents[1]
CANDIDATES = TASK / "inputs/candidate-bank/candidates"
OUTPUT = TASK / "results/risk-geometry"
DATA = Path("/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json")
COUNTS = {"TRAIN": 85813, "TUNE": 17475}
SCHEMA_VERSION = 1
DEFAULT_TIMES = np.arange(1, 9) * 0.5
EGO_HALF_LENGTH_M = (4.049 + 1.127) / 2
EGO_HALF_WIDTH_M = 2.297 / 2
EGO_REAR_TO_CENTER_M = (4.049 - 1.127) / 2
MAX_MARGIN_M = 25.0
MISSING_TIME_S = 6.0
ROLE_NAMES = ("lead", "crossing", "static", "vulnerable", "motion_unknown")
DYNAMIC_NAMES = ("vehicle", "bicycle", "pedestrian")
FEATURE_NAMES = (
    "actor_margin_min_m",
    "actor_margin_t0_to_1s_m", "actor_margin_t1_to_2s_m",
    "actor_margin_t2_to_3s_m", "actor_margin_after_3s_m",
    "actor_overlap_fraction", "actor_first_overlap_s",
    "actor_swept_first_contact_s", "actor_local_ttc_min_s",
    *(f"actor_{role}_margin_min_m" for role in ROLE_NAMES),
    "map_available", "map_corner_margin_min_m",
    "map_corner_margin_t0_to_1s_m", "map_corner_margin_t1_to_2s_m",
    "map_corner_margin_t2_to_3s_m", "map_corner_margin_after_3s_m",
    "map_center_margin_min_m", "map_corner_outside_fraction",
    "map_first_corner_outside_s",
    "speed_max_mps", "speed_final_mps", "acceleration_long_min_mps2",
    "acceleration_long_max_mps2", "acceleration_lat_abs_max_mps2",
    "jerk_abs_max_mps3", "yaw_rate_abs_max_radps",
)


@dataclass(frozen=True)
class SceneGeometry:
    token: str
    timestamp_us: int
    location: str
    origin_xy: np.ndarray
    origin_yaw: float
    ego_velocity_xy: np.ndarray
    actors: np.ndarray
    # Columns: center x/y, yaw, half length/width, velocity x/y, dynamic, known, vulnerable.


def _rotation(yaw):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array([[cosine, -sine], [sine, cosine]])


def _frame_pose(frame):
    w, x, y, z = frame["ego2global_rotation"]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.asarray(frame["ego2global_translation"][:2], dtype=np.float64), yaw


def _track_index(annotations, boxes):
    ids = tuple(annotations["track_tokens"])
    if len(ids) != len(boxes):
        raise ValueError("Unaligned actor track tokens and boxes")
    return ids


def prepare_scene(history_frames, *, current_token=None):
    """Read a current frame and up to three actual preceding observations in timestamp order.

    Callers pass only frames available at decision time and can bind the current token.
    Arrays of actor centers and dimensions use the current rear-axle x-forward/y-left frame.
    """
    frames = tuple(history_frames)
    if not 1 <= len(frames) <= 4:
        raise ValueError("Expected the current frame and up to three preceding frames")
    current = frames[-1]
    times = np.asarray([frame["timestamp"] for frame in frames], dtype=np.int64)
    if (current_token is not None and current["token"] != current_token
            or np.any(np.diff(times) <= 0)
            or any(frame["log_name"] != current["log_name"] for frame in frames)):
        raise ValueError(f"History does not end at the requested decision {current_token}")
    origin, yaw = _frame_pose(current)
    annotations = current["anns"]
    boxes = np.asarray(annotations["gt_boxes"], dtype=np.float64).reshape(-1, 7)
    tracks = _track_index(annotations, boxes)
    names = np.asarray(annotations["gt_names"], dtype=str)
    if len(names) != len(boxes):
        raise ValueError("Unaligned actor names and boxes")
    valid = (np.isfinite(boxes[:, [0, 1, 3, 4, 6]]).all(axis=1)
             & (boxes[:, 3:5] > 0).all(axis=1) & (names != "ego"))
    names, boxes = names[valid], boxes[valid]
    ids = {key: i for i, key in enumerate(np.asarray(tracks, dtype=object)[valid]) if key}
    if len(ids) != sum(bool(key) for key in np.asarray(tracks, dtype=object)[valid]):
        raise ValueError(f"Duplicate current actor track at {current['token']}")
    actors = np.zeros((len(boxes), 10), dtype=np.float64)
    actors[:, :5] = boxes[:, [0, 1, 6, 3, 4]]
    actors[:, 3:5] *= 0.5
    dynamic = np.isin(names, DYNAMIC_NAMES)
    actors[:, 7] = dynamic
    actors[:, 8] = ~dynamic  # Static semantic categories have zero velocity.
    actors[:, 9] = np.isin(names, ("bicycle", "pedestrian"))
    numerator = np.zeros((len(boxes), 2), dtype=np.float64)
    denominator = np.zeros(len(boxes), dtype=np.float64)
    current_rotation = _rotation(yaw)
    for frame, time in zip(frames[:-1], times[:-1], strict=True):
        seconds = (times[-1] - time) / 1e6
        if not 0.1 <= seconds <= 2.5:
            continue
        old = frame["anns"]
        previous = np.asarray(old["gt_boxes"]).reshape(-1, 7)
        matches = [
            (j, ids[key]) for j, key in enumerate(_track_index(old, previous))
            if key in ids and dynamic[ids[key]]
        ]
        if not matches:
            continue
        past_i, current_i = np.asarray(matches).T
        if len(np.unique(current_i)) != len(current_i):
            raise ValueError(f"Duplicate historical actor track at {frame['token']}")
        xy = previous[past_i, :2]
        finite = np.isfinite(xy).all(axis=1)
        xy, current_i = xy[finite], current_i[finite]
        past_origin, past_yaw = _frame_pose(frame)
        historical = (xy @ _rotation(past_yaw - yaw).T
                      + (past_origin - origin) @ current_rotation)
        # Least squares slope through the current detection; longer baselines get more weight.
        numerator[current_i] += seconds * (actors[current_i, :2] - historical)
        denominator[current_i] += seconds**2
    seen = denominator > 0
    actors[seen, 5:7] = numerator[seen] / denominator[seen, None]
    speeds = np.linalg.norm(actors[:, 5:7], axis=1)
    sane = seen & (speeds <= 55.0)
    actors[sane, 8] = 1
    actors[~sane, 5:7] = 0
    velocity = np.asarray(current["ego_dynamic_state"][:2], dtype=np.float64)
    if not np.isfinite(np.r_[origin, yaw, velocity]).all():
        raise ValueError(f"Invalid vehicle pose/dynamics for {current['token']}")
    return SceneGeometry(
        current["token"], int(times[-1]), current["map_location"], origin,
        yaw, velocity, actors,
    )


def scene_from_log(frames, frame_index, token):
    """Select the exact decision-time prefix for a supplied score-free case index."""
    if frame_index < 0 or frame_index >= len(frames):
        raise IndexError(f"Invalid decision frame index for {token}: {frame_index}")
    return prepare_scene(frames[max(0, frame_index - 3):frame_index + 1], current_token=token)


@njit
def _sat(x, y, c, s, ac, ass, al, aw, vx, vy, lookahead):
    # Separating-axis slack is positive for separation and nonpositive for overlap.
    dot = c * ac + s * ass
    cross = c * ass - s * ac
    radius = (
        EGO_HALF_LENGTH_M + abs(dot) * al + abs(cross) * aw,
        EGO_HALF_WIDTH_M + abs(cross) * al + abs(dot) * aw,
        al + abs(dot) * EGO_HALF_LENGTH_M + abs(cross) * EGO_HALF_WIDTH_M,
        aw + abs(cross) * EGO_HALF_LENGTH_M + abs(dot) * EGO_HALF_WIDTH_M,
    )
    position = (x * c + y * s, -x * s + y * c, x * ac + y * ass, -x * ass + y * ac)
    speed = (vx * c + vy * s, -vx * s + vy * c, vx * ac + vy * ass, -vx * ass + vy * ac)
    start, end = 0.0, lookahead
    margin = -MAX_MARGIN_M
    for i in range(4):
        distance = abs(position[i]) - radius[i]
        margin = max(margin, distance)
        if abs(speed[i]) < 1e-9:
            if distance > 0:
                end = -1.0
        else:
            a = (-radius[i] - position[i]) / speed[i]
            b = (radius[i] - position[i]) / speed[i]
            start = max(start, min(a, b))
            end = min(end, max(a, b))
    return margin, start if start <= end else MISSING_TIME_S


@njit
def _window(t):
    if t <= 1.0:
        return 0
    if t <= 2.0:
        return 1
    if t <= 3.0:
        return 2
    return 3


@njit
def _map_distance(x, y, grid, lower, origin, map_cos, map_sin):
    world_x = origin[0] + x * map_cos - y * map_sin
    world_y = origin[1] + x * map_sin + y * map_cos
    col = int(np.floor((world_x - lower[0]) / CELL_M))
    row = int(np.floor((world_y - lower[1]) / CELL_M))
    if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
        return grid[row, col] / 100.0
    return -LIMIT_M


@njit
def _features(poses, times, actors, grid, lower, origin, origin_yaw):
    size = len(poses)
    out = np.empty((size, 23), dtype=np.float32)
    map_available = grid.size != 0
    map_cos, map_sin = np.cos(origin_yaw), np.sin(origin_yaw)
    actor_cos, actor_sin = np.cos(actors[:, 2]), np.sin(actors[:, 2])
    actor_speed = np.sqrt(actors[:, 5] ** 2 + actors[:, 6] ** 2)
    actor_radius = np.hypot(actors[:, 3], actors[:, 4])
    for candidate in range(size):
        row = out[candidate]
        row[:5] = MAX_MARGIN_M
        row[5] = 0
        row[6:9] = MISSING_TIME_S
        row[9:14] = MAX_MARGIN_M
        row[14] = map_available
        row[15:21] = LIMIT_M if map_available else 0
        row[21] = 0
        row[22] = MISSING_TIME_S
        old_x, old_y = 0.0, 0.0
        previous_t = 0.0
        for j, t in enumerate(times):
            x, y, yaw = poses[candidate, j]
            dt = t - previous_t
            vx, vy = (x - old_x) / dt, (y - old_y) / dt
            c, s = np.cos(yaw), np.sin(yaw)
            center_x = x + c * EGO_REAR_TO_CENTER_M
            center_y = y + s * EGO_REAR_TO_CENTER_M
            window = _window(t)
            old_x, old_y = x, y
            previous_t = t

            margin = MAX_MARGIN_M
            for i in range(len(actors)):
                a = actors[i]
                actor_vx, actor_vy = a[5], a[6]
                dx = a[0] + actor_vx * t - center_x
                dy = a[1] + actor_vy * t - center_y
                rvx, rvy = actor_vx - vx, actor_vy - vy
                # The SAT margin is a projection, hence the sqrt(2) factor in this bound.
                reach = MAX_MARGIN_M * 1.414214 + actor_radius[i] + 3 + np.hypot(rvx, rvy)
                if dx * dx + dy * dy > reach * reach:
                    continue
                gap, tau = _sat(dx, dy, c, s, actor_cos[i], actor_sin[i], a[3], a[4],
                                rvx, rvy, 1.0)
                margin = min(margin, gap)
                if tau < MISSING_TIME_S:
                    row[7] = min(row[7], t + tau)
                    row[8] = min(row[8], tau)
                along, lateral = dx * c + dy * s, -dx * s + dy * c
                motion_long = actor_vx * c + actor_vy * s
                motion_lat = -actor_vx * s + actor_vy * c
                if a[8] and along > 0 and abs(lateral) < 3.0 and motion_long > 0.7:
                    row[9] = min(row[9], gap)
                if a[8] and abs(motion_lat) > 0.7 and abs(motion_lat) >= abs(motion_long) * 0.55:
                    row[10] = min(row[10], gap)
                if a[8] and actor_speed[i] <= 0.5:
                    row[11] = min(row[11], gap)
                if a[9]:
                    row[12] = min(row[12], gap)
                if a[7] and not a[8]:
                    row[13] = min(row[13], gap)
            row[0] = min(row[0], margin)
            row[1 + window] = min(row[1 + window], margin)
            if margin <= 0:
                row[5] += 1
                row[6] = min(row[6], t)

            if map_available:
                center_margin = _map_distance(center_x, center_y, grid, lower, origin, map_cos, map_sin)
                row[20] = min(row[20], center_margin)
                for lon in (-EGO_HALF_LENGTH_M, EGO_HALF_LENGTH_M):
                    for lat in (-EGO_HALF_WIDTH_M, EGO_HALF_WIDTH_M):
                        edge_x, edge_y = center_x + lon * c - lat * s, center_y + lon * s + lat * c
                        edge = _map_distance(edge_x, edge_y, grid, lower, origin, map_cos, map_sin)
                        row[15] = min(row[15], edge)
                        row[16 + window] = min(row[16 + window], edge)
                        if edge < 0:
                            row[21] += 1
                            row[22] = min(row[22], t)
        row[5] /= len(times)
        row[21] /= 4 * len(times)
    return out


def _interpolate(plan, times, step):
    if not (0 < step <= 0.5):
        raise ValueError("Maximum sample interval must be within (0, 0.5] seconds")
    steps = np.ceil(np.diff(np.r_[0.0, times]) / step - 1e-9).astype(int)
    if np.max(steps) == 1:
        return plan, times
    grid = np.concatenate([
        np.linspace(start, end, n + 1)[1:]
        for start, end, n in zip(np.r_[0.0, times[:-1]], times, steps, strict=True)
    ])
    source = np.concatenate([np.zeros_like(plan[:, :1]), plan], axis=1)
    source[..., 2] = np.unwrap(source[..., 2], axis=1)
    full_times = np.r_[0.0, times]
    right = np.searchsorted(full_times, grid)
    weight = ((grid - full_times[right - 1]) / (full_times[right] - full_times[right - 1]))[None, :, None]
    return source[:, right - 1] * (1 - weight) + source[:, right] * weight, grid


def _motion_features(plan, times, current_velocity):
    """Approximate candidate dynamics directly on the supplied pose grid."""
    dt = np.diff(np.r_[0.0, times])
    xy = plan[..., :2]
    velocity = np.diff(xy, axis=1, prepend=np.zeros_like(xy[:, :1])) / dt[None, :, None]
    previous = np.broadcast_to(current_velocity, (len(plan), 1, 2))
    acceleration = np.diff(velocity, axis=1, prepend=previous) / dt[None, :, None]
    yaw = plan[..., 2]
    rates = np.diff(yaw, axis=1, prepend=np.zeros_like(yaw[:, :1]))
    rates = np.abs(np.arctan2(np.sin(rates), np.cos(rates)) / dt)
    cosine, sine = np.cos(yaw), np.sin(yaw)
    longitudinal = acceleration[..., 0] * cosine + acceleration[..., 1] * sine
    lateral = -acceleration[..., 0] * sine + acceleration[..., 1] * cosine
    speed = np.linalg.norm(velocity, axis=-1)
    jerk = np.linalg.norm(np.diff(acceleration, axis=1) / dt[None, 1:, None], axis=-1)
    return np.stack((
        speed.max(axis=1), speed[:, -1], longitudinal.min(axis=1), longitudinal.max(axis=1),
        np.abs(lateral).max(axis=1), jerk.max(axis=1, initial=0), rates.max(axis=1),
    ), axis=-1).astype(np.float32)


def risk_features(plan, scene, *, times=None, sample_step=0.25, map_root=RASTER_ROOT):
    """Return finite float32 features for plan shaped (..., T, 3).

    Pose origin is the current rear axle, and times are positive seconds from that frame.
    Omitted times are 0.5-second increments. Use the same times and sample step for train
    and fresh candidates. A missing map is allowed only when explicitly passing map_root=None.
    """
    plan = np.asarray(plan, dtype=np.float64)
    if plan.ndim < 2 or plan.shape[-1] != 3 or plan.shape[-2] == 0 or not np.isfinite(plan).all():
        raise ValueError("Expected finite candidate poses (..., T, 3)")
    length = plan.shape[-2]
    times = np.arange(1, length + 1) * 0.5 if times is None else np.asarray(times, dtype=np.float64)
    if (times.shape != (length,) or not np.isfinite(times).all()
            or np.any(np.diff(np.r_[0.0, times]) <= 0) or times[-1] > 5.0):
        raise ValueError("Expected strictly increasing candidate times in (0, 5] seconds")
    candidates = plan.reshape(-1, length, 3)
    flat, grid_times = _interpolate(candidates, times, sample_step)
    if map_root is None:
        raster, lower = np.empty((0, 0), dtype=np.int16), np.zeros(2)
    else:
        raster, lower = load_raster(scene.location, Path(map_root))
    data = _features(flat, grid_times, scene.actors, raster, lower,
                     scene.origin_xy, scene.origin_yaw)
    data = np.concatenate((data, _motion_features(candidates, times, scene.ego_velocity_xy)), axis=-1)
    return data.reshape(*plan.shape[:-2], len(FEATURE_NAMES))


def load_risk(split, root=OUTPUT):
    """Return (candidate-order token, risk, feature names) for the frozen TRAIN/TUNE bank."""
    if split not in COUNTS:
        raise ValueError(f"Unsupported bank split: {split}")
    with np.load(Path(root) / f"{split}.npz", allow_pickle=False) as archive:
        token, values = archive["token"], archive["risk"]
        names = tuple(archive["feature_names"].tolist())
        if (int(archive["schema_version"]) != SCHEMA_VERSION or names != FEATURE_NAMES
                or len(token) != COUNTS[split] or values.shape != (len(token), 2, 3, len(names))):
            raise ValueError(f"Unexpected risk archive schema or coverage for {split}")
    return token, values, names


def _index(path):
    source = json.loads(path.read_bytes())
    entries = {}
    for split in COUNTS:
        for i in source["indices"][split]:
            row = source["rows"][i]
            token = row["token"]
            if token in entries:
                raise ValueError(f"Repeated source token: {token}")
            entries[token] = (split, row["raw_path"], int(row["frame_index"]), row["log_name"])
    return entries


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save_npz(path, **arrays):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def _save_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def build(data, candidates, output, map_root, *, preview=None):
    index = _index(data)
    source_paths = defaultdict(list)
    records = {}
    start = monotonic()
    for split, expected in COUNTS.items():
        candidates_path = candidates / split
        paths = sorted(candidates_path.glob("*.npz"))
        manifest = candidates_path / "manifest.json"
        metadata = json.loads(manifest.read_bytes())
        paths = paths[:preview]
        tokens, plans = [], []
        for path in paths:
            if _sha(path) != metadata["shards"][path.stem]["sha256"]:
                raise ValueError(f"Candidate shard checksum mismatch: {path}")
            with np.load(path, allow_pickle=False) as bank:
                if bank["heads"].tolist() != [b"il", b"rl"] or bank["seeds"].tolist() != metadata["seeds"]:
                    raise ValueError(f"Candidate axis mismatch: {path}")
                for local, raw_token in enumerate(bank["token"]):
                    token = raw_token.decode()
                    role, raw_path, frame_index, log = index[token]
                    if role != split or bank["log_name"][local].decode() != log:
                        raise ValueError(f"Source mismatch for {token}")
                    source_paths[raw_path].append((split, len(tokens), token, frame_index))
                    tokens.append(raw_token)
                plans.append(bank["trajectory"])
        if len(set(tokens)) != len(tokens) or (preview is None and len(tokens) != expected):
            raise ValueError(f"Candidate token coverage mismatch for {split}")
        poses = np.concatenate(plans)
        records[split] = {
            "token": np.asarray(tokens, dtype="S16"), "plan": poses,
            "risk": np.full((*poses.shape[:-2], len(FEATURE_NAMES)), np.nan, dtype=np.float32),
            "candidate_manifest_sha256": _sha(manifest), "locations": Counter(),
            "actor_counts": Counter(), "geometry": Counter(),
        }
    examples = []
    logs = []
    for log_i, (path, references) in enumerate(sorted(source_paths.items()), 1):
        raw_path = Path(path)
        stat = raw_path.stat()
        logs.append({"path": path, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                     "scenes": len(references)})
        # NAVSIM pickles store entire logs. Only the bound prefix per token reaches geometry.
        with raw_path.open("rb") as stream:
            frames = pickle.load(stream)
        for split, row, token, frame_index in sorted(references, key=lambda x: x[3]):
            record = records[split]
            scene = scene_from_log(frames, frame_index, token)
            values = risk_features(record["plan"][row], scene, times=DEFAULT_TIMES, map_root=map_root)
            record["risk"][row] = values
            record["locations"][scene.location] += 1
            actor = scene.actors
            record["actor_counts"].update({
                "valid": len(actor), "mobile": int(actor[:, 7].sum()),
                "mobile_with_history_velocity": int(((actor[:, 7] == 1) & (actor[:, 8] == 1)).sum()),
                "vulnerable": int(actor[:, 9].sum()),
            })
            record["geometry"].update({
                "candidate_overlap": int(np.count_nonzero(values[..., 5])),
                "candidate_corner_outside": int(np.count_nonzero(values[..., 21])),
                "candidate_map_available": int(np.count_nonzero(values[..., 14])),
            })
            if len(examples) < 10 or not any(s["location"] == scene.location for s in examples):
                examples.append({
                    "token": token, "split": split, "frame_index": frame_index,
                    "location": scene.location, "t_us": scene.timestamp_us,
                    "history_t_us": [int(f["timestamp"]) for f in frames[max(0, frame_index - 3):frame_index + 1]],
                    "rear_axle_utm_xy": scene.origin_xy.tolist(), "rear_axle_yaw_rad": scene.origin_yaw,
                    "actors": len(actor), "first_candidate": dict(zip(FEATURE_NAMES, values[0, 0].tolist(), strict=True)),
                })
        if log_i % 25 == 0 or log_i == len(source_paths):
            print(f"{log_i}/{len(source_paths)} logs elapsed_s={monotonic() - start:.1f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, record in records.items():
        token, risk = record["token"], record["risk"]
        if not np.isfinite(risk).all() or not (risk[..., 14] == 1.0).all():
            raise ValueError(f"Incomplete geometry in {split}")
        path = output / f"{split}.npz"
        _save_npz(path, token=token, risk=risk, schema_version=SCHEMA_VERSION,
                  feature_names=np.asarray(FEATURE_NAMES), heads=np.asarray([b"il", b"rl"]),
                  seeds=np.asarray([20261121, 20261122, 20261123]), times_s=DEFAULT_TIMES)
        summary[split] = {
            "n_scenes": len(token), "shape": list(risk.shape), "dtype": str(risk.dtype),
            "locations": dict(record["locations"]), "actor_counts": dict(record["actor_counts"]),
            "geometry": dict(record["geometry"]),
            "candidate_manifest_sha256": record["candidate_manifest_sha256"],
            "risk_sha256": _sha(path),
        }
    _save_json(output / "acceptance.json", {
        "schema_version": SCHEMA_VERSION, "full": preview is None, "elapsed_s": monotonic() - start,
        "source_index": str(data), "source_index_sha256": _sha(data),
        "source_logs": logs, "candidate_root": str(candidates),
        "map_raster_sha256": {f.name: _sha(f) for f in sorted(map_root.glob("*.npz"))},
        "source_code_sha256": {Path(__file__).name: _sha(__file__),
                               "risk_map.py": _sha(Path(__file__).with_name("risk_map.py"))},
        "feature_names": FEATURE_NAMES, "splits": summary, "coordinate_examples": examples,
    })
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--map-root", type=Path, default=RASTER_ROOT)
    parser.add_argument("--preview", type=int, help="Number of candidate shards per split")
    args = parser.parse_args()
    if args.preview is not None and args.output == OUTPUT:
        parser.error("Pass a separate --output for a preview")
    build(args.data, args.candidates, args.output, args.map_root, preview=args.preview)


if __name__ == "__main__":
    main()
