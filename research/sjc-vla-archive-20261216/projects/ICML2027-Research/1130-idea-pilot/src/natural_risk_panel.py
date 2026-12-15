"""Freeze input-only NAVSIM v1.1 risk enrichment with full recording isolation."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import pickle
from time import monotonic

import numpy as np

from qwen_cohort import PILOT, QUERIES, SCORING, digest, drive_id, read, write_local

OUT = PILOT / "results/natural-risk-panel"
MANIFEST = OUT / "inputs.json"
PLAN = PILOT / "notes/natural-risk-panel.md"
NAVTEST = PILOT / "inputs/qwen-navtest-lockbox.json"
TUNE = PILOT / "results/navsim-native-bank/tune-inputs.json"
SALT = "icml27-navsim-natural-risk-v1"
CLASSES = ("closing_lead", "crossing_cut_in")
QUOTA = 48
MAX_PER_DRIVE = 3
CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")
DYNAMIC = {"vehicle", "bicycle", "pedestrian"}
TOLERANCE_US = 25000
LEAD = {"ego_min_mps": 2.5, "lateral_abs_m": 2.0, "heading_abs_rad": np.deg2rad(30),
        "target_vx_min_mps": -0.5, "target_vy_abs_mps": 1.2, "gap_m": [3.0, 30.0],
        "closing_min_mps": 1.5, "ttc_s": [0.8, 4.0], "rear_axle_to_front_bumper_m": 4.049}
CROSS = {"ego_min_mps": 2.5, "longitudinal_m": [2.0, 50.0], "lateral_abs_m": [1.8, 20.0],
         "target_speed_min_mps": 0.75, "target_vy_abs_min_mps": .8, "initial_distance_min_m": 4.0,
         "closest_distance_max_m": 3.0, "closest_time_s": [0.5, 4.0], "closest_lateral_abs_m": 2.2,
         "ego_rear_axle_to_center_m": 1.461}
TRACK_RULE = {"minimum_historical_matches": 2, "minimum_oldest_lag_s": .95, "maximum_fit_residual_rms_m": .8,
              "velocity_magnitude_ceiling_mps": 55.0, "slots_us": [-1500000, -1000000, -500000, 0],
              "per_adjacent_slot_tolerance_us": TOLERANCE_US, "total_span_tolerance_us": TOLERANCE_US}


def hashed(domain, *keys):
    return sha256(":".join((SALT, domain, *map(str, keys))).encode()).digest()


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def pose(frame):
    w, x, y, z = frame["ego2global_rotation"]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.asarray(frame["ego2global_translation"][:2], dtype=float), yaw


@lru_cache(maxsize=4)
def frames_for(raw_path):
    with Path(raw_path).open("rb") as stream:
        return pickle.load(stream)


def tracks(frame):
    ann = frame["anns"]
    boxes = np.asarray(ann["gt_boxes"], dtype=float).reshape(-1, 7)
    labels = list(map(str, ann["gt_names"]))
    ids = list(map(str, ann["track_tokens"]))
    if len(boxes) != len(labels) or len(boxes) != len(ids):
        raise ValueError("Misaligned released pre-decision boxes and track tokens")
    counts = Counter(ids)
    return {k: (label, box) for k, label, box in zip(ids, labels, boxes, strict=True)
            if k and counts[k] == 1 and label in DYNAMIC and np.isfinite(box[[0, 1, 3, 4, 6]]).all()
            and (box[3:5] > 0).all()}


def known_motion(history, timestamps):
    """Align released past centers into the current rear-axle frame; never use velocity annotations."""
    now_xy, yaw = pose(history[-1])
    current = tracks(history[-1])
    actor_history = defaultdict(list)
    for frame, when in zip(history[:-1], timestamps[:-1], strict=True):
        old_xy, old_yaw = pose(frame)
        relative_translation = (old_xy - now_xy) @ rotation(yaw)
        aligned_rotation = rotation(old_yaw - yaw).T
        dt = (when - timestamps[-1]) / 1e6
        for k, (label, box) in tracks(frame).items():
            if k in current and label == current[k][0]:
                local = box[:2] @ aligned_rotation + relative_translation
                actor_history[k].append((float(dt), local, frame["token"]))
    for k, (label, box) in current.items():
        seen = actor_history[k]
        if len(seen) < TRACK_RULE["minimum_historical_matches"]:
            continue
        t = np.array([item[0] for item in seen])
        if -t.min() < TRACK_RULE["minimum_oldest_lag_s"]:
            continue
        xy = np.stack([item[1] for item in seen])
        if not np.isfinite(xy).all():
            continue
        v = ((xy - box[:2]) * t[:, None]).sum(0) / (t @ t)
        error = xy - box[:2] - t[:, None] * v
        rms = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
        if (rms > TRACK_RULE["maximum_fit_residual_rms_m"] or np.linalg.norm(v) > TRACK_RULE["velocity_magnitude_ceiling_mps"]):
            continue
        details = {"track_token": k, "category": label, "current_box_xy_lw_yaw": box[[0, 1, 3, 4, 6]].tolist(),
                   "fitted_velocity_mps": v.tolist(), "fit_residual_rms_m": rms,
                   "past_frames": [{"token": item[2], "relative_s": item[0], "current_frame_xy_m": item[1].tolist()} for item in seen]}
        yield details, box, v


def both_filters(label, box, velocity, ego):
    props = {}
    x, y = box[:2]
    heading = np.arctan2(np.sin(box[6]), np.cos(box[6]))
    vx, vy = velocity
    half_projection = 0.5 * (box[3] * abs(np.cos(heading)) + box[4] * abs(np.sin(heading)))
    gap = x - LEAD["rear_axle_to_front_bumper_m"] - half_projection
    closing = ego[0] - vx
    if (label == "vehicle" and ego[0] >= LEAD["ego_min_mps"] and abs(y) <= LEAD["lateral_abs_m"]
            and abs(heading) <= LEAD["heading_abs_rad"] and vx >= LEAD["target_vx_min_mps"]
            and abs(vy) <= LEAD["target_vy_abs_mps"] and LEAD["gap_m"][0] <= gap <= LEAD["gap_m"][1]
            and closing >= LEAD["closing_min_mps"]):
        ttc = gap / closing
        if LEAD["ttc_s"][0] <= ttc <= LEAD["ttc_s"][1]:
            props[CLASSES[0]] = {"bumper_gap_m": float(gap), "closing_mps": float(closing), "ttc_s": float(ttc)}
    if (ego[0] >= CROSS["ego_min_mps"] and CROSS["longitudinal_m"][0] <= x <= CROSS["longitudinal_m"][1]
            and CROSS["lateral_abs_m"][0] <= abs(y) <= CROSS["lateral_abs_m"][1]
            and np.linalg.norm(velocity) >= CROSS["target_speed_min_mps"] and abs(vy) >= CROSS["target_vy_abs_min_mps"]):
        start = np.array([x - CROSS["ego_rear_axle_to_center_m"], y])
        relative = velocity - ego
        speed2 = relative @ relative
        if speed2 > 1e-9 and np.linalg.norm(start) >= CROSS["initial_distance_min_m"]:
            t = -(start @ relative) / speed2
            closest = start + t * relative
            if (CROSS["closest_time_s"][0] <= t <= CROSS["closest_time_s"][1]
                    and np.linalg.norm(closest) <= CROSS["closest_distance_max_m"]
                    and abs(closest[1]) <= CROSS["closest_lateral_abs_m"]):
                props[CLASSES[1]] = {"closest_time_s": float(t), "closest_distance_m": float(np.linalg.norm(closest)),
                                     "closest_relative_xy_m": closest.tolist()}
    return props


def examine(q):
    frames = frames_for(q["raw_path"])
    j = q["frame_index"]
    if j < 3 or frames[j]["token"] != q["token"]:
        return {"status": "invalid_current_history_index"}
    history = frames[j - 3:j + 1]
    now = history[-1]
    t = np.array([p["timestamp"] for p in history], dtype=np.int64)
    base = {"scene": now["scene_token"], "history_timestamps_us": t.tolist(),
            "history_frame_tokens": [x["token"] for x in history]}
    if (any(p["log_name"] != q["log_name"] for p in history) or not np.all(np.abs(np.diff(t) - 500000) < TOLERANCE_US)
            or abs(int(t[-1] - t[0]) - 1500000) >= TOLERANCE_US):
        return {**base, "status": "irregular_or_noncausal_history"}
    if any(not np.allclose(p["lidar2ego"], np.eye(4), atol=1e-8, rtol=0) for p in history):
        return {**base, "status": "nonidentity_lidar_reference"}
    ego = np.asarray(now["ego_dynamic_state"][:2], dtype=float)
    if not np.isfinite(ego).all() or ego[0] < min(LEAD["ego_min_mps"], CROSS["ego_min_mps"]):
        return {**base, "status": "ego_speed_below_cutoff_or_invalid"}
    hit = {k: [] for k in CLASSES}
    known = 0
    for row, box, velocity in known_motion(history, t):
        known += 1
        for source, fields in both_filters(row["category"], box, velocity, ego).items():
            hit[source].append({**row, **fields})
    hit[CLASSES[0]].sort(key=lambda r: (r["ttc_s"], r["track_token"]))
    hit[CLASSES[1]].sort(key=lambda r: (r["closest_distance_m"], r["track_token"]))
    state = "qualifies" if any(hit.values()) else "no_qualifying_risk" if known else "no_supported_actor_track"
    return {**base, "status": state, "published_current_navigation": np.asarray(now["driving_command"]).tolist(),
            "ego_xy_velocity_mps": ego.tolist(), "known_moving_or_stationary_tracks": known, "qualifying_actors": hit}


def available(item, examined):
    q = item["query"]
    if examined["published_current_navigation"] not in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]):
        return "invalid_navigation"
    if not Path(item["scoring"]["cache_v1"]).is_file():
        return "missing_metric_cache_path"
    j = q["frame_index"]
    frames = frames_for(q["raw_path"])[j - 3:j + 1]
    if not all((Path(q["sensor_root"]) / row["cams"][c]["data_path"]).is_file() for row in frames for c in CAMERAS):
        return "missing_causal_sensor_path"
    return "pass"


def freeze():
    if MANIFEST.exists():
        existing = read(MANIFEST)
        if any(digest(Path(p)) != h for p, h in existing["source_sha256"].items()):
            raise ValueError("Natural risk data bindings changed after the input freeze")
        print(f"Existing frozen {len(existing['cases'])} risk cases", flush=True)
        return
    start = monotonic()
    query_table, official = read(QUERIES), read(SCORING)["TRAIN"]
    test, tune = read(NAVTEST)["cases"], read(TUNE)["cases"]
    excluded_test = {drive_id(i["query"]["log_name"]) for i in test}
    excluded_tune = {drive_id(i["query"]["log_name"]) for i in tune}
    if len(excluded_test) != 44 or len(excluded_tune) != 32:
        raise ValueError("The two prior population exclusions changed")
    excluded = excluded_test | excluded_tune
    used_scenes = {r["scene"] for r in test + tune}
    groups = defaultdict(lambda: defaultdict(list))
    blocked_count = 0
    for entry in official:
        q = query_table[entry["query"]]
        if "TRAIN" not in q["splits"] or any(entry[k] != q[k] for k in ("log_name", "token")):
            raise ValueError("Inconsistent published split binding")
        log = q["log_name"]
        drive = drive_id(log)
        if drive in excluded:
            blocked_count += 1
            continue
        groups[drive][log].append({"query_id": entry["query"], "query": q, "scoring": entry})
    ranked = sorted(groups, key=lambda s: (hashed("drive", s), s))
    ordered = {s: [row for log in sorted(groups[s], key=lambda k: (hashed("log", k), k))
                     for row in sorted(groups[s][log], key=lambda x: (hashed("token", x["query"]["token"]), x["query"]["token"]))]
               for s in ranked}
    chosen, examined, traversal = [], {}, []
    count_class, count_drive = Counter(), Counter()
    for round_index in range(MAX_PER_DRIVE):
        for drive in ranked:
            remaining = [k for k in CLASSES if count_class[k] < QUOTA]
            remaining.sort(key=lambda k: count_class[k])
            if not remaining:
                break
            fallback = picked = None
            n_reviewed = 0
            for row in ordered[drive]:
                q = row["query"]
                token = q["token"]
                if token not in examined:
                    info = examine(q)
                    if info["status"] == "qualifies":
                        info["asset_path_check"] = available(row, info)
                    examined[token] = {"token": token, "session": drive, "log_name": q["log_name"],
                                       "raw_path": q["raw_path"], "frame_index": int(q["frame_index"]), **info}
                n_reviewed += 1
                info = examined[token]
                if (info["status"] != "qualifies" or info["scene"] in used_scenes or info["asset_path_check"] != "pass"):
                    continue
                if info["qualifying_actors"][remaining[0]]:
                    picked = (row, info, remaining[0])
                    break
                if len(remaining) == 2 and fallback is None and info["qualifying_actors"][remaining[1]]:
                    fallback = (row, info, remaining[1])
            picked = picked or fallback
            traversal.append({"round": round_index + 1, "session": drive, "anchors_reviewed": n_reviewed,
                              "preferred_class": remaining[0], "picked": None if picked is None else picked[1]["token"]})
            if picked is None:
                continue
            row, info, risk = picked
            target = info["qualifying_actors"][risk][0]
            seed = [int.from_bytes(hashed("action", info["token"], k)[:4], "big") for k in range(4)]
            if len(set(seed)) != len(seed):
                raise ValueError("Duplicate per-query action noise seed")
            chosen.append({**row, "index": len(chosen), "role": "natural_risk_enriched_confirmation", "scene": info["scene"],
                           "session": drive, "risk_class": risk, "screening_target": target,
                           "history_timestamps_us": info["history_timestamps_us"], "history_frame_tokens": info["history_frame_tokens"],
                           "navigation_raw": info["published_current_navigation"], "action_seeds": seed})
            count_class[risk] += 1
            count_drive[drive] += 1
            used_scenes.add(info["scene"])
            if len(chosen) % 16 == 0:
                print(f"Matched {len(chosen)}/96, classes={dict(count_class)}, {len(count_drive)} sessions, {monotonic()-start:.2f}s", flush=True)
    totals = {"cases": len(chosen), "sessions": len(count_drive), "class_counts": dict(count_class),
              "max_in_any_session": max(count_drive.values(), default=0), "distinct_raw_scenes": len({r["scene"] for r in chosen}),
              "screened_unique_queries": len(examined), "official_train_queries": len(official),
              "queries_excluded_with_prior_drives": blocked_count, "eligible_official_input_sessions": len(ranked)}
    assert totals["distinct_raw_scenes"] == len(chosen) and totals["max_in_any_session"] <= MAX_PER_DRIVE
    sources = (QUERIES, SCORING, NAVTEST, TUNE, PLAN, Path(__file__))
    auditors = OUT / "screening-audit.json"
    write_local(auditors, {"status_counts": dict(Counter(r["status"] for r in examined.values())),
                          "asset_checks": dict(Counter(r["asset_path_check"] for r in examined.values() if "asset_path_check" in r)),
                          "totals": totals, "case_scans": list(examined.values()), "drive_passes": traversal,
                          "eligible_drives_ordered": ranked, "screening_seconds": monotonic() - start})
    write_local(MANIFEST, {"dataset": "NAVSIM v1.1 internal TRAIN target-only", "selection": "causal risk enrichment, not population sampling",
                          "salt": SALT, "limits": {"per_class": QUOTA, "max_per_session": MAX_PER_DRIVE, "expected": 96},
                          "rules": {CLASSES[0]: LEAD, CLASSES[1]: CROSS, "tracks": TRACK_RULE}, "counts": totals,
                          "excluded_NAVTEST_drives": sorted(excluded_test), "excluded_TUNE_drives": sorted(excluded_tune),
                          "source_sha256": {str(p): digest(p) for p in sources},
                          "screening_audit_sha256": digest(auditors), "cases": chosen})
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze",))
    parser.parse_args()
    freeze()
