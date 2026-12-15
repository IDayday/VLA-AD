"""Build causal source-compatible RGB and ego features for the TUNE ranking bank."""

import argparse
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from navsim_native_bank import MANIFEST, ROOT
import navsim_motion_inputs as native
from navsim_motion_clearance_inputs import STATIC_NAMES, TARGET_SIZE, geometry, measure, public_observation
from navsim_motion_clearance_choices import observed_speed, support
from qwen_cohort import digest, read, write_local


def perception(model, case, manifest_sha):
    with patch.object(native, "MANIFEST_SHA", manifest_sha), patch.object(native, "OUTPUT", ROOT):
        data = native.input_receipt(model, case)
    frame, longitudinal, times, images = public_observation(case, data)
    camera, track, diagnostics = geometry(frame, data["track"], data["front_image_size"])
    rgb = []
    if track["found"]:
        for path in images:
            with Image.open(path) as image:
                if list(image.size) != data["front_image_size"]:
                    raise ValueError("Actual camera dimensions changed")
                rgb.append(cv2.resize(np.asarray(image.convert("RGB")), TARGET_SIZE, interpolation=cv2.INTER_AREA))
    texture = measure(rgb, track, camera, longitudinal, times)
    static = np.r_[data["ego"], data["current_detector"]]
    if static.shape != (12,) or not np.isfinite(static).all():
        raise ValueError("Invalid source-compatible static12")
    speed, method = observed_speed({"static12": static, "no_front_vehicle_detected": not track["found"],
                                   "texture": texture, "ssdlite_history_speed_mps": data["track"]})
    return {**data, "static12": static.tolist(), "static12_names": list(STATIC_NAMES),
            "speed_method": method, "front_speed_mps": float(speed), "speed_support_mps": support(speed).tolist(),
            "physical_applicability": bool(data["front_group"]), "texture": texture,
            "calibrated_camera_geometry": diagnostics}


def binding(manifest_sha):
    from world_rgb_tracker import WEIGHT

    base = Path(__file__).parent
    inputs = [Path(__file__), base / "navsim_motion_inputs.py", base / "navsim_motion_clearance_inputs.py",
              base / "navsim_motion_clearance_choices.py", base / "world_rgb_tracker.py",
              base / "motion_template_track.py", base / "motion_metric_readout.py",
              WEIGHT.parent / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"]
    return {"manifest_sha256": manifest_sha, "files_sha256": {str(path): digest(path) for path in inputs}}


def run(limit):
    from world_rgb_tracker import load_model

    sha = digest(MANIFEST)
    identity = binding(sha)
    fingerprint = ROOT / "perception-binding.json"
    if fingerprint.is_file() and read(fingerprint) != identity:
        raise ValueError("Frozen perception provenance changed")
    write_local(fingerprint, identity)
    cases = read(MANIFEST)["cases"][:limit]
    model = None
    started = monotonic()
    for i, case in enumerate(cases, 1):
        path = ROOT / "perception" / f"{case['query']['token']}.json"
        if not path.is_file():
            model = load_model(2, "ssdlite") if model is None else model
            write_local(path, perception(model, case, sha))
        elif read(path)["manifest_sha256"] != sha:
            raise ValueError(f"Different frozen input for {path}")
        if i % 10 == 0 or i == len(cases):
            print(f"Causal per-scene features {i}/{len(cases)} elapsed={monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args().limit)
