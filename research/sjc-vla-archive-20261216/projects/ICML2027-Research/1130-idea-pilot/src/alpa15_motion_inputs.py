"""Freeze and validate the Alpamayo 1.5 HUGSIM visual-history control inputs."""

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from qwen_cohort import PILOT, digest, read, write_local
from world_view_inputs import CAMERAS, require
from world_view_qwen import rgb_from_zip
from world_view_render import array_sha

ALPA = PILOT.parents[1] / "Alpamayo"
NATIVE = ALPA / "1121-first-baselines/code/hugsim"
SOURCE = PILOT / "inputs/world-motion/manifest.json"
SOURCE_RENDER = SOURCE.parent / "rendered"
ROOT = PILOT / "inputs/world-motion-alpa15"
PANEL = ROOT / "manifest.json"
SUPPLEMENT = ROOT / "supplement"
SALT = "icml27-alpa15-motion-recheck-v1"
DT_US = 250_000
REQUEST_OFFSETS = (-300_000, -200_000, -100_000, 0)
CAPTURE_OFFSETS = (-500_000, -250_000, -250_000, 0)
WORLDS = ("slow", "fast")
LOGICAL_CAMERAS = ("camera_cross_left_120fov", "camera_front_wide_120fov",
                   "camera_cross_right_120fov", "camera_front_tele_30fov")
BRANCHES = (*WORLDS, "repeated_current")


def sha_json(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def freeze():
    candidates = [row for row in read(SOURCE)["cases"] if row["gap_kind"] == "middle"]
    order = sorted(candidates, key=lambda case: sha_json([SALT, "roster", case]))
    used = set()
    selected = []
    for case in order:
        if case["group"] in used:
            continue
        used.add(case["group"])
        seed = {purpose: int(sha_json([SALT, purpose, case["id"]])[:8], 16)
                for purpose in ("text_seed", "action_seed")}
        selected.append({"id": case["id"], "group": case["group"], "pair_id": case["pair_id"],
                         "input_sha256": sha_json(case), **seed})
        if len(selected) == 20:
            break
    require(len(selected) == 20, "Need 20 different reconstructions at the one middle gap")
    result = {"source_manifest": str(SOURCE), "source_manifest_sha256": digest(SOURCE), "salt": SALT,
              "gap_kind": "middle", "expected_pairs": len(selected), "branches": list(BRANCHES),
              "selection": "sort by salted complete input content SHA-256, one per reconstruction, before opening renders or outcomes",
              "requested_slots_us": list(REQUEST_OFFSETS), "causal_capture_slots_us": list(CAPTURE_OFFSETS),
              "repeat_current_slots_us": [0] * len(REQUEST_OFFSETS), "cases": selected}
    if PANEL.is_file():
        require(read(PANEL) == result, "Frozen Alpamayo 1.5 input panel changed")
    else:
        write_local(PANEL, result)
    print(f"Frozen {len(selected)} Alpamayo 1.5 motion pairs at a single gap", flush=True)


def selected(ids=()):
    manifest = read(PANEL)
    require(manifest["source_manifest_sha256"] == digest(SOURCE), "Frozen Qwen input manifest changed")
    raw = {case["id"]: case for case in read(SOURCE)["cases"]}
    rows = [(entry, raw[entry["id"]]) for entry in manifest["cases"] if not ids or entry["id"] in ids]
    require(not ids or {entry["id"] for entry, _ in rows} == set(ids), "Unknown selected case")
    require(all(entry["input_sha256"] == sha_json(case) and case["gap_kind"] == "middle" for entry, case in rows),
            "Selected input identity changed")
    return rows


def source_render(case):
    return SOURCE_RENDER / case["id"]


def focal_time(case):
    step = case["decision_step"]
    require(step >= 6 and len(case["ego_states_prefix"]) == step + 1, "Incomplete native ego prefix")
    require(all(round(row["timestamp"] * 1_000_000) == i * DT_US
                for i, row in enumerate(case["ego_states_prefix"])), "Native ego time is not 4 Hz")
    return step * DT_US


def inspect_source(case):
    folder = source_render(case)
    if (folder / "RENDER_FAILED.json").is_file():
        return {"state": "source_rejected", "reason": read(folder / "RENDER_FAILED.json")["reason"]}
    if not (folder / "RENDER.json").is_file():
        return {"state": "source_not_ready"}
    receipt = read(folder / "RENDER.json")
    t0 = focal_time(case)
    archive_path = folder / "frames.zip"
    require(receipt["case_id"] == case["id"] and receipt["pair_id"] == case["pair_id"]
            and receipt["frames_sha256"] == digest(archive_path), "Mismatched original motion render")
    if not receipt["current_rgb_exact"] or not receipt["all_historical_physical_contacts_excluded"]:
        return {"state": "source_rejected", "reason": "Physical prefix or equal current image did not pass"}
    by_time = {frame["time_us"]: frame for frame in receipt["exposures"]}
    require({t0 - 500_000, t0} <= by_time.keys(), "The source render lacks t−0.5 or t0")
    frames = {world: {} for world in WORLDS}
    with zipfile.ZipFile(archive_path) as archive:
        for t in (t0 - 500_000, t0):
            for world, label in zip(WORLDS, ("left_sha256", "right_sha256"), strict=True):
                frames[world][t] = {}
                for camera in CAMERAS:
                    rgb = rgb_from_zip(archive, world, camera, t)
                    expected = by_time[t]["pixel_differences"][camera]["traffic_intervention"][label]
                    require(array_sha(rgb) == expected, "Original PNG content failed its own render hash")
                    frames[world][t][camera] = rgb
    require(all(np.array_equal(frames["slow"][t0][camera], frames["fast"][t0][camera]) for camera in CAMERAS),
            "Focal images disagree despite the original receipt")
    return {"state": "source_ready", "receipt": receipt, "frames": frames, "metadata": by_time,
            "receipt_sha256": digest(folder / "RENDER.json")}


def capture_selection(t0, captures):
    captures = sorted(captures)
    indices = [bisect_right(captures, t0 + offset) - 1 for offset in REQUEST_OFFSETS]
    require(min(indices) >= 0, "There is not a causal exposure for every 1.5 request slot")
    times = [captures[i] for i in indices]
    require(tuple(t - t0 for t in times) == CAPTURE_OFFSETS, "Missing genuine t−0.25 capture; use no temporal substitute")
    return times


def rgb_with_tele(images, exposure):
    # Reuse the calibrated crop and OpenCV sampling in the native HUGSIM actor.
    sys.path.insert(0, str(NATIVE))
    try:
        import simulator
    finally:
        sys.path.pop(0)
    return simulator.policy_rgb({"rgb": images}, {"cam_params": exposure["cameras"]}, "1.5")


def load_case(entry, case):
    source = inspect_source(case)
    require(source["state"] == "source_ready", f"Source motion frame not available: {source['state']}")
    root = SUPPLEMENT / case["id"]
    receipt = read(root / "RENDER.json")
    t0 = focal_time(case)
    added = t0 - DT_US
    require(receipt["case_id"] == case["id"] and receipt["input_sha256"] == entry["input_sha256"]
            and receipt["source_receipt_sha256"] == source["receipt_sha256"] and receipt["focal_replay_exact"]
            and receipt["frames_sha256"] == digest(root / "frames.zip")
            and [frame["time_us"] for frame in receipt["exposures"]] == [added, t0],
            "Supplement does not prove the exact native pose and focal pixels")
    metadata = {**source["metadata"], added: receipt["exposures"][0]}
    visual = source["frames"]
    with zipfile.ZipFile(root / "frames.zip") as archive:
        expected = {f"{world}/{camera}/{added}.png" for world in WORLDS for camera in CAMERAS}
        require(len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected,
                "Missing or duplicate t−0.25 native captures")
        for world in WORLDS:
            visual[world][added] = {}
            for camera in CAMERAS:
                rgb = rgb_from_zip(archive, world, camera, added)
                require(array_sha(rgb) == metadata[added]["rgb_sha256"][world][camera], "Invalid supplement PNG hash")
                visual[world][added][camera] = rgb
    captures = tuple(capture_selection(t0, visual["slow"]))
    mapped = {world: {t: rgb_with_tele(visual[world][t], metadata[t]) for t in set(captures)} for world in WORLDS}
    require(all(np.array_equal(mapped["slow"][t0][camera], mapped["fast"][t0][camera])
                for camera in mapped["slow"][t0]), "Four native focal views do not agree")
    mapped["repeated_current"] = {t0: mapped["slow"][t0]}
    return mapped, {"case_id": case["id"], "group": case["group"], "t0_us": t0,
                    "requested_times_us": [t0 + offset for offset in REQUEST_OFFSETS], "captures_us": list(captures),
                    "repeat_captures_us": [t0] * len(REQUEST_OFFSETS), "shared_ego_sha256": sha_json(case["ego_states_prefix"]),
                    "source_render_sha256": source["receipt_sha256"], "supplement_render_sha256": digest(root / "RENDER.json"),
                    "short_window_difference_pixels": {str(t): {camera: int(np.any(mapped["slow"][t][camera] != mapped["fast"][t][camera], axis=2).sum())
                        for camera in mapped["slow"][t]} for t in set(captures)}}


def cpu_preflight():
    details = []
    for entry, case in selected():
        source = inspect_source(case)
        row = {"id": case["id"], "group": case["group"], "state": source["state"],
               "shared_ego_sha256": sha_json(case["ego_states_prefix"])}
        if source["state"] == "source_ready":
            t0 = focal_time(case)
            available = source["frames"]
            focal = [rgb_with_tele(available[world][t0], source["metadata"][t0]) for world in WORLDS]
            require(all(np.array_equal(focal[0][camera], focal[1][camera]) for camera in focal[0]), "Focal tele differs")
            row.update(t0_us=t0, source_render_sha256=source["receipt_sha256"],
                       focal_four_cameras_sha256={name: array_sha(image) for name, image in focal[0].items()})
            fresh = SUPPLEMENT / case["id"] / "RENDER.json"
            if fresh.is_file():
                _, proof = load_case(entry, case)
                row.update(state="ready_for_native_driver", verified=proof)
            else:
                try:
                    capture_selection(t0, available["slow"])
                except ValueError:
                    row["state"] = "missing_t_minus_250ms"
                else:
                    raise AssertionError("The source-only bridge must not silently duplicate a causal slot")
        elif "reason" in source:
            row["reason"] = source["reason"]
        details.append(row)
    path = ROOT / "cpu-preflight.json"
    counts = {state: sum(row["state"] == state for row in details) for state in sorted({row["state"] for row in details})}
    write_local(path, {"manifest_sha256": digest(PANEL), "counts": counts, "cases": details})
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "preflight"))
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else cpu_preflight)()
