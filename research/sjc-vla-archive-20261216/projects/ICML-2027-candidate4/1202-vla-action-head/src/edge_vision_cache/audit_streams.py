"""Measure repeatable visual inputs and existing wall time on recorded G2 AlpaSim streams."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image

TASK = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TASK / "src"), str(TASK / "src/edge_waymo")]
from alpasim_parallel_trace import rows
from common import bind, once, read

CAMERAS = {0: "camera_cross_left_120fov", 1: "camera_front_wide_120fov",
           2: "camera_cross_right_120fov", 3: "camera_rear_left_70fov",
           5: "camera_rear_right_70fov", 6: "camera_front_tele_30fov"}
ROOT = TASK / "runtime/edge-external/alpasim"
OUT = TASK / "runtime/edge-vision-cache"


def digest_bytes(raw):
    return sha256(raw).hexdigest()


def capture_frames(asl, *, keep_payloads=False):
    cameras = {}
    hasher = sha256()
    for kind, event in rows(asl, hasher):
        if kind != "driver_camera_image":
            continue
        image = event.driver_camera_image.camera_image
        key = image.logical_id, image.frame_end_us
        capture = image.image_bytes if keep_payloads else digest_bytes(image.image_bytes)
        if key in cameras and cameras[key] != capture:
            raise ValueError(f"More than one image for {key}")
        cameras[key] = capture
    return cameras, hasher.hexdigest()


def trace_for(receipt):
    result = read(receipt)
    if not result["success"]:
        raise ValueError(f"Source rollout unsuccessful: {receipt}")
    trace = receipt.parent.parent / "input_trace" / f"{result['rollout_uuid']}.jsonl"
    asl = Path(result["rollout_directory"]) / "rollout.asl"
    data = [json.loads(line) for line in trace.read_text().splitlines()]
    return trace, asl, result, data


def observe(receipt):
    trace, asl, result, data = trace_for(receipt)
    payloads, asl_hash = capture_frames(asl, keep_payloads=True)
    digests = {key: digest_bytes(value) for key, value in payloads.items()}
    seen, old = set(), set()
    counts = Counter()
    statistics_rows = []
    for row in data:
        obs = row["observation"]
        absolute = [(camera, (CAMERAS[camera], row["t0_us"] + offset))
                    for camera, offset in zip(obs["camera_slots"], obs["capture_offsets_us"], strict=True)]
        if len(absolute) != 22 or any(key not in payloads for _, key in absolute):
            raise ValueError(f"Unresolved actual camera frame in {trace}")
        keys = [(camera, digests[key]) for camera, key in absolute]
        if "capture_sha256" in obs:
            for (_, key), known in zip(absolute, obs["capture_sha256"], strict=True):
                with Image.open(BytesIO(payloads[key])) as image:
                    rgb = np.asarray(image).transpose(2, 0, 1)[None].copy()
                fingerprint = sha256(f"{tuple(rgb.shape)}:torch.uint8".encode())
                fingerprint.update(rgb)
                if fingerprint.hexdigest() != known:
                    raise ValueError(f"Replay pixels differ from the recorded G2 camera at {key}")
            counts["recorded_raw_rgb_hashes_verified"] += len(keys)
        counts["camera_slots"] += len(keys)
        counts["previous_decision_exact_camera_jpeg"] += sum(key in old for key in keys)
        counts["ever_seen_exact_camera_jpeg"] += sum(key in seen for key in keys)
        counts["within_call_duplicates"] += len(keys) - len(set(keys))
        stats = {"t0_us": row["t0_us"], "seed": row["seed"], "seconds": row["elapsed_s"],
                 "previous_decision_hits": sum(key in old for key in keys),
                 "within_clip_hits": sum(key in seen for key in keys)}
        old = set(keys)
        seen |= old
        statistics_rows.append(stats)
    values = [row["elapsed_s"] for row in data]
    return {"clip": result["clip_id"], "model": result["model"], "receipt": bind(receipt),
            "trace": bind(trace), "asl": {"path": str(asl), "sha256": asl_hash}, "decisions": len(data),
            "rendered_frames": len(payloads), "counts": dict(counts), "rollout_wall_s": result["seconds"],
            "predict_total_s": sum(values), "first_prediction_s": values[0],
            "warm_prediction_median_s": statistics.median(values[1:]),
            "predict_fraction_of_rollout": sum(values) / result["seconds"], "per_decision": statistics_rows}


def run():
    receipts = []
    for location in ("dsw-v2", "two-lane-dsw-v1", "two-lane-dsw-mixed-v1"):
        receipts.extend(sorted((ROOT / location).glob("**/receipts/*.json")))
    if not receipts:
        raise ValueError("No previously accepted AlpaSim DSW receipts")
    aggregate = [observe(receipt) for receipt in receipts]
    once(OUT / "audit.json", {"status": "REAL_ALPASIM_VISUAL_REPEAT_AUDIT", "sources": aggregate,
                              "code": bind(Path(__file__))})
    for row in aggregate:
        print(row["model"], row["clip"], row["decisions"], row["counts"],
              row["warm_prediction_median_s"], row["predict_fraction_of_rollout"], flush=True)


if __name__ == "__main__":
    run()
