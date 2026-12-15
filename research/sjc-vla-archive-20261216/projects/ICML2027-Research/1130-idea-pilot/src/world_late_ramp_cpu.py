"""Incremental score-free DINO, optical flow and RGB detector processing for late-ramp."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import sleep

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from feedback_data import TASK, save_json

INPUT = TASK / "inputs/world-late-ramp"
MANIFEST = "late-ramp.json"
BASE = TASK / "inputs/world-motion"
OUT = TASK / "results/world-vision/motion"
LEGACY = (OUT / "status.json", OUT / "acceptance.json")
TRACKER = {"ssdlite": TASK / "results/world-ssdlite", "rcnn": TASK / "results/world-rgb-tracker"}
WORLDS = ("slow", "fast")


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root):
    path = root / MANIFEST
    all_cases = read(path)["cases"]
    known = {row["id"] for row in all_cases}
    if len(all_cases) != len(known) or len(all_cases) != 73 or not all(
        name.endswith("-late-ramp") and all(c.isalnum() or c in "-_" for c in name) for name in known
    ):
        raise ValueError("Expected 73 uniquely scoped late-ramp cases")
    return path, all_cases


def legacy_detector_progress():
    all_source = [r["id"] for file in ("manifest.json", "equal-endpoints.json")
                  for r in read(BASE / file)["cases"]]
    if len(set(all_source)) != 268:
        raise ValueError("Original detector coverage is not 268 cases")
    return sum((TRACKER["rcnn"] / "motion" / f"{name}.json").is_file() for name in all_source)


def render_ready(root, case):
    product = root / "rendered" / case["id"]
    return (product / "frames.zip").is_file() and (product / "RENDER.json").is_file()


def visual_paths(case):
    name = case["id"]
    return [OUT / kind / f"{name}-{world}{suffix}"
            for kind, suffix in (("single-world-flow", ".npz"), ("single-world-ego", ".json"),
                                 ("single-world-history", ".json")) for world in WORLDS]


def inspect_visual(root, case, fields_already_checked):
    name = case["id"]
    path = OUT / "offline-audit" / f"{name}.json"
    if not path.is_file() or not all(p.is_file() for p in visual_paths(case)):
        return None
    audit = read(path)
    render = read(root / "rendered" / name / "RENDER.json")
    times = [int(i) * 250000 for i in case["exposure_steps"]]
    if (audit["case_id"] != name or audit["frames_sha256"] != render["frames_sha256"]
            or not audit["current_same_rgb"] or audit["times_us"] != times
            or len(audit["offline_pair_differences"]) != 4):
        raise ValueError(f"Invalid separately scoped visual receipt for {name}")
    sources = set()
    for world in WORLDS:
        item = audit[world]
        history = read(OUT / "single-world-history" / f"{name}-{world}.json")
        if (history != {"case_id": name, "side": world, **item}
                or item["timestamps_us"] != times or len(item["observation_ids"]) != 4):
            raise ValueError(f"Single-world metadata differs from the source clock at {name}/{world}")
        with np.load(TASK / item["flow_file"], allow_pickle=False) as flow:
            tensor = flow["flow_px"]
            if (tensor.shape != (3, 224, 392, 2) or not np.isfinite(tensor).all()
                    or flow["time_us"].tolist() != times):
                raise ValueError(f"Invalid bidimensional flow at {name}/{world}")
        for ref in item["embedding_files"]:
            sources.add(ref)
            if ref in fields_already_checked:
                continue
            with np.load(TASK / ref, allow_pickle=False) as f:
                token, patch = f["cls"], f["patch"]
                if token.shape != (768,) or patch.shape != (16, 28, 768) or (
                    not np.isfinite(token).all() or not np.isfinite(patch).all()
                ):
                    raise ValueError(f"Invalid frozen DINO asset: {ref}")
            fields_already_checked.add(ref)
    return {"source_sha256": audit["frames_sha256"], "current_same_png_bytes": audit["current_same_png_bytes"],
            "first_same_rgb": audit["offline_pair_differences"][0]["same_rgb"],
            "distinct_embeddings": sorted(sources), "audit_sha256": sha(path)}


def inspect_det_flow(case, detector):
    name = case["id"]
    det = TRACKER[detector] / "motion" / f"{name}.json"
    flow = TASK / "results" / f"motion-flow-{detector}" / f"{name}.json"
    if not det.is_file() or not flow.is_file():
        return None
    d, f = read(det), read(flow)
    if (d["id"] != name or f["id"] != name or f["detector"] != detector
            or set(d["worlds"]) != set(WORLDS) or set(f["worlds"]) != set(WORLDS)
            or d["worlds"]["slow"]["rgb_ids"][-1] != d["worlds"]["fast"]["rgb_ids"][-1]):
        raise ValueError(f"Invalid {detector} identity for {name}")
    found, valid = {}, {}
    for world in WORLDS:
        source = d["worlds"][world]
        item = f["worlds"][world]
        if len(source["rgb_ids"]) != 4 or len(source["track"]["track_boxes"]) != 4 or any(
            len(item[key]) != 3 for key in ("valid", "scale", "speed_estimates_mps")
        ) or not np.isfinite(item["terminal_speed_mps"]):
            raise ValueError(f"Invalid {detector} flow at {name}/{world}")
        if not all((TRACKER[detector] / "detections" / f"{rgb}.json").is_file() for rgb in source["rgb_ids"]):
            raise ValueError(f"Missing per-image {detector} cache for {name}/{world}")
        found[world] = source["track"]["found"]
        valid[world] = sum(item["valid"])
    return {"detector_sha256": sha(det), "motion_flow_sha256": sha(flow), "tracks_found": found, "flow_valid": valid}


def run(root, follow, use_rcnn, interval, threads):
    if not 0 < interval <= 60:
        raise ValueError("Use a poll interval between 0 and 60 seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".late-ramp.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (root / MANIFEST).is_file():
            if not follow:
                raise FileNotFoundError(root / MANIFEST)
            save_json(OUT / "late-ramp-status.json", {"state": "waiting_manifest", "input": str(root)})
            sleep(interval)
        source, cases = manifest(root)
        run_bound(root, source, cases, follow, use_rcnn, interval, threads)


def run_bound(root, source, cases, follow, use_rcnn, interval, threads):
    from motion_flow import one as flow_one

    seen = {"dino_and_flow": {}, "ssdlite": {}, "rcnn": {}}
    checked = set()
    source_sha = sha(source)
    legacy_start = {str(path): sha(path) for path in LEGACY}
    models = {}
    models_ready = False
    writers = {}
    while True:
        if sha(source) != source_sha:
            raise ValueError("Frozen late-ramp manifest changed during extraction")
        rendered = [case for case in cases if render_ready(root, case)]
        if rendered and not models_ready:
            import torch
            from world_image_features import Dinov2Model, MODEL, motion_run
            from world_rgb_tracker import load_model, process

            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
            models["dino"] = Dinov2Model.from_pretrained(str(MODEL), local_files_only=True).float().eval()
            models["ssdlite"] = load_model(threads, "ssdlite")
            writer_scopes = read(TASK / "inputs/world-pairs/worlds.json")
            writer_pairs = {p["pair_id"]: p for p in read(TASK / "inputs/world-pairs/pairs.json")}
            writers = {"motion_run": motion_run, "process": process, "scopes": writer_scopes, "pairs": writer_pairs}
            models_ready = True
        if models_ready and any(c["id"] not in seen["dino_and_flow"] for c in rendered):
            _, _, errors = writers["motion_run"](
                models["dino"], root, 0, manifest_groups=((MANIFEST, "late_ramp"),),
                status_name="status-dino-late-ramp.json", threads=threads,
            )
            if errors:
                raise ValueError("DINO/Farneback extraction has errors in status-dino-late-ramp.json")
        for case in rendered:
            name = case["id"]
            if name not in seen["dino_and_flow"]:
                info = inspect_visual(root, case, checked)
                if info is not None:
                    seen["dino_and_flow"][name] = info
        available = [c for c in rendered if c["id"] in seen["dino_and_flow"]]
        legacy_r = legacy_detector_progress()
        for detector in ("ssdlite", "rcnn"):
            if detector == "rcnn" and (not use_rcnn or legacy_r != 268):
                continue
            waiting = [c for c in available if c["id"] not in seen[detector]]
            if not waiting:
                continue
            if detector == "rcnn" and follow:
                waiting = waiting[:4]
            if detector not in models:
                models[detector] = load_model(threads, "fasterrcnn")
            writers["process"](models[detector], writers["scopes"], writers["pairs"], waiting,
                               TRACKER[detector], motion_root=root)
            for case in waiting:
                if flow_one(case, detector):
                    item = inspect_det_flow(case, detector)
                    if item is not None:
                        seen[detector][case["id"]] = item
        legacy_now = {str(path): sha(path) for path in LEGACY}
        if legacy_now != legacy_start:
            raise ValueError("Original DINO visual-board receipts changed unexpectedly")
        required = ("dino_and_flow", "ssdlite", "rcnn") if use_rcnn else ("dino_and_flow", "ssdlite")
        expected = len(cases)
        all_finished = all(len(seen[stage]) == expected for stage in required)
        snapshot = {"state": "accepted" if all_finished else "working",
                    "manifest_sha256": source_sha, "expected": expected, "render_ready": len(rendered),
                    "per_stage": {k: len(v) for k, v in seen.items()}, "legacy_rcnn_complete": legacy_r,
                    "legacy_dino_receipt_sha256": legacy_start, "cpu_torch_threads": threads,
                    "rcnn_phase_requires_complete_original_268": True,
                    "missing_by_stage": {stage: sorted({c["id"] for c in cases} - set(seen[stage]))
                                         for stage in required}}
        save_json(OUT / "late-ramp-status.json", snapshot)
        print(json.dumps(snapshot["per_stage"]), "render ready", len(rendered), "legacy RCNN", legacy_r, flush=True)
        for stage, stages in (("ssdlite", ("dino_and_flow", "ssdlite")), ("full", required)):
            if all(len(seen[k]) == expected for k in stages) and (stage != "full" or use_rcnn):
                file = OUT / ("acceptance-late-ramp.json" if stage == "full" else "acceptance-late-ramp-ssdlite.json")
                if file.is_file():
                    previous = read(file)
                    if (previous["manifest_sha256"] != source_sha or previous["state"] != "accepted"
                            or previous["accepted_stages"] != list(stages)
                            or previous["artifacts"] != {k: seen[k] for k in stages}):
                        raise ValueError(f"Previously accepted scoped outputs changed: {file}")
                    continue
                rolls = {k: dict(Counter(world for row in seen[k].values()
                                        for world, flag in row["tracks_found"].items() if flag))
                         for k in stages if k != "dino_and_flow"}
                save_json(file, {**snapshot, "state": "accepted", "accepted_stages": stages,
                                 "confirmed_all_current_rgb_equal": True, "dino_unique_embeddings": len(checked),
                                 "tracks_found": rolls,
                                 "sources_sha256": {f: sha(TASK / "src" / f) for f in (
                                     "world_late_ramp_cpu.py", "world_image_features.py", "world_rgb_tracker.py", "motion_flow.py")},
                                 "artifacts": {k: seen[k] for k in stages}})
        if all_finished or not follow:
            break
        if use_rcnn and legacy_r == 268 and any(case["id"] not in seen["rcnn"] for case in available):
            continue
        sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--ssdlite-only", action="store_true")
    parser.add_argument("--threads", type=int, default=1, choices=(1, 2))
    parser.add_argument("--interval", type=float, default=10)
    args = parser.parse_args()
    if args.stage == "plan":
        print({"root": str(args.input), "manifest_ready": (args.input / MANIFEST).is_file(),
               "original_rcnn_complete": legacy_detector_progress(), "legacy_dino": {str(p): sha(p) for p in LEGACY}})
    else:
        run(args.input, args.follow, not args.ssdlite_only, args.interval, args.threads)
