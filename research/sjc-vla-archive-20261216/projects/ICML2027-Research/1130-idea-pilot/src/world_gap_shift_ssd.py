"""Compute the public SSDLite and three range-rate estimates for the blind gap-shift inputs."""

import argparse
import fcntl
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import sleep
import zipfile

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from PIL import Image

from feedback_data import TASK, save_json

ROOT = TASK / "inputs/world-gap-shift"
SOURCE = ROOT / "manifest.json"
OUT = TASK / "results/world-ssdlite"
WORLDS = ("slow", "fast")
RATES = ("speed_last2_mps", "speed_linear_mps", "speed_quadratic_mps")


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def identities():
    fields = ("id", "group", "pair_id", "exposure_steps", "ego_states_prefix")
    candidates = [{k: v[k] for k in fields} for v in read(SOURCE)["cases"]]
    ids = {c["id"] for c in candidates}
    if len(candidates) != len(ids) or len(ids) != 54 or not all(
        n.startswith("gs-") and all(c in "0123456789abcdef" for c in n[3:]) for n in ids
    ):
        raise ValueError("Expected the frozen 54 blind gap-shift cases")
    return candidates


def ready(item):
    path = ROOT / "rendered" / item["id"]
    return (path / "RENDER.json").is_file() and (path / "frames.zip").is_file()


def verify_case(case):
    name = case["id"]
    target = OUT / "motion" / f"{name}.json"
    raw_dir = ROOT / "rendered" / name
    render_path = raw_dir / "RENDER.json"
    archive_path = raw_dir / "frames.zip"
    render = read(render_path)
    result = read(target)
    if (result["id"] != name or render["case_id"] != name or not render["current_rgb_exact"]
            or set(result["worlds"]) != set(WORLDS) or sha(archive_path) != render["frames_sha256"]):
        raise ValueError(f"Detector inputs for the frozen render changed: {name}")
    exposures = [int(k) * 250000 for k in case["exposure_steps"]]
    if len(exposures) != 4 or np.diff(exposures).tolist() != [500000] * 3:
        raise ValueError(f"Bad front view clock for {name}")
    checks = {}
    with zipfile.ZipFile(archive_path) as frames:
        for world in WORLDS:
            row = result["worlds"][world]
            expected = []
            for time in exposures:
                with Image.open(BytesIO(frames.read(f"{world}/CAM_FRONT/{time}.png"))) as img:
                    rgb = img.convert("RGB")
                    expected.append(sha256(rgb.tobytes() + str(rgb.size).encode()).hexdigest())
            if row["rgb_ids"] != expected:
                raise ValueError(f"SSDLite RGB digest differs from raw exposure at {name}/{world}")
            if not all((OUT / "detections" / f"{rgb}.json").is_file() for rgb in expected):
                raise ValueError(f"SSDLite image detections missing for {name}/{world}")
            track = row["track"]
            if len(track["track_boxes"]) != 4 or track["found"] and (
                any(k not in track for k in RATES) or not np.isfinite([track[k] for k in RATES]).all()
            ):
                raise ValueError(f"Invalid SSDLite tracking record for {name}/{world}")
            checks[world] = bool(track["found"])
    if result["worlds"]["slow"]["rgb_ids"][-1] != result["worlds"]["fast"]["rgb_ids"][-1]:
        raise ValueError(f"SSDLite focal RGB differs at {name}")
    return {"case_id": name, "frames_sha256": render["frames_sha256"], "render_sha256": sha(render_path),
            "tracker_sha256": sha(target), "track_found": checks}


def run(follow, interval):
    from world_rgb_tracker import load_model, process, WEIGHT

    if not 0 < interval <= 60:
        raise ValueError("Use a poll interval between 0 and 60 seconds")
    cases = identities()
    source_sha = sha(SOURCE)
    accepted = {}
    model = None
    weight = WEIGHT.parent / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    with (OUT / ".gap-shift.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            visible = [c for c in cases if ready(c)]
            newly_ready = [c for c in visible if c["id"] not in accepted]
            if newly_ready:
                if model is None:
                    model = load_model(1, "ssdlite")
                    worlds = read(TASK / "inputs/world-pairs/worlds.json")
                    pairs = {r["pair_id"]: r for r in read(TASK / "inputs/world-pairs/pairs.json")}
                for case in newly_ready:
                    if process(model, worlds, pairs, [case], OUT, motion_root=ROOT) != 1:
                        raise ValueError(f"Detector did not publish {case['id']}")
                    accepted[case["id"]] = verify_case(case)
            if source_sha != sha(SOURCE):
                raise ValueError("Blind gap-shift manifest changed during extraction")
            status = {"expected": 54, "render_ready": len(visible), "verified": len(accepted),
                      "pending": sorted({c["id"] for c in cases} - accepted.keys()),
                      "manifest_sha256": source_sha}
            save_json(OUT / "gap-shift-status.json", status)
            print("gap-shift RGB traces", len(accepted), "/54", "render ready", len(visible), flush=True)
            if len(accepted) == len(cases):
                save_json(OUT / "gap-shift-acceptance.json",
                          {**status, "status": "accepted", "feature_source_fields": [
                              "id", "pair_id", "exposure_steps", "ego_states_prefix"],
                           "front_views_per_world": 4, "rates": RATES, "weights_sha256": sha(weight),
                           "track_found_by_world": {w: sum(r["track_found"][w] for r in accepted.values())
                                                    for w in WORLDS},
                           "rows": [accepted[c["id"]] for c in cases]})
                return
            if not follow:
                return
            sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--interval", type=float, default=8)
    args = parser.parse_args()
    run(args.follow, args.interval)
