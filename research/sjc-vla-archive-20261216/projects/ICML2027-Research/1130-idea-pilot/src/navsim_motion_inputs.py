"""Read frozen NAVTEST inputs and match the HUGSIM current-observation interface."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image

# Initializes the pinned NAVSIM input path before importing its modules.
from qwen_runtime import WEIGHTS, input_signature
from nav_input import observations, load_scene
from policy import yaw_from_quaternion
from qwen_cohort import PILOT, digest, read, write_local
from world_pair_physics import wheelbase

MANIFEST = PILOT / "inputs/qwen-navtest-lockbox.json"
MANIFEST_SHA = "0a07c54f08fa17bb0c57502780717ad082d9b8d93cd1331de73fd370f46f90c7"
OUTPUT = PILOT / "results/navsim-motion-transfer"
VARIANTS = ("current_p", "current_retimed", "history_p")


def cases():
    if digest(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Frozen NAVTEST manifest changed")
    roster = read(MANIFEST)["cases"]
    if (len(roster) != 128 or len({row["session"] for row in roster}) != 44
            or len({row["scene"] for row in roster}) != 128
            or [row["index"] for row in roster] != list(range(128))):
        raise ValueError("Unexpected NAVTEST coverage")
    return roster


def target(stage, case):
    return OUTPUT / stage / (case["query"]["token"] + ".json")


def check_observation(case, frames, times):
    current = frames[-1]
    if (times.tolist() != case["history_timestamps_us"]
            or [f["token"] for f in frames] != case["history_frame_tokens"]
            or current["scene_token"] != case["scene"]
            or np.asarray(current["driving_command"]).tolist() != case["navigation_raw"]):
        raise ValueError("Raw observations disagree with the frozen NAVTEST input")


def qwen_scenes(case):
    natural, obs = load_scene(case["query"])
    if (obs["published_timestamps_us"] != case["history_timestamps_us"]
            or obs["history_frame_tokens"] != case["history_frame_tokens"]
            or obs["scene"] != case["scene"] or obs["navigation_raw"] != case["navigation_raw"]):
        raise ValueError("Qwen observations disagree with the frozen NAVTEST input")
    single = replace(natural, views={view: [images[-1]] * 4 for view, images in natural.views.items()})
    return single, natural, obs


def ego_features(frames, timestamps):
    offsets = (timestamps - timestamps[-1]) * 1e-6
    dynamics = np.asarray([row["ego_dynamic_state"] for row in frames], dtype=float)
    headings = np.unwrap(yaw_from_quaternion(*np.asarray([f["ego2global_rotation"] for f in frames]).T))
    if dynamics.shape != (4, 4) or not np.isfinite(dynamics).all() or not np.isfinite(headings).all():
        raise ValueError("Incomplete logged ego dynamics")
    speed, acceleration = dynamics[-1, [0, 2]]
    previous = np.interp([-0.5, -1.0, -1.5], offsets, dynamics[:, 0])
    dyaw = headings[-1] - np.interp(-0.25, offsets, headings)
    steer = np.arctan(-wheelbase() * dyaw / (0.25 * speed)) if speed > 0.15 else 0.0
    return np.r_[speed, steer, acceleration, previous]


def detector_features(track, width, height):
    if not track["found"]:
        return np.array([0.0, 35.0, 0.0, 0.0, 0.0, 0.0])
    x0, y0, x1, y1 = track["focal_box"]
    return np.r_[1, np.clip(track["depth_m"][-1], 0, 80), (x0 + x1) / (2 * width),
                 (y0 + y1) / (2 * height), (x1 - x0) / width, (y1 - y0) / height]


def input_receipt(model, case):
    from world_rgb_tracker import detect, track

    frames, timestamps, _, selected, regular = observations(case["query"])
    check_observation(case, frames, timestamps)
    ego = ego_features(frames, timestamps)
    query = case["query"]

    camera_data = [frames[i]["cams"]["CAM_F0"] for i in selected]
    paths = [Path(query["sensor_root"]) / row["data_path"] for row in camera_data]
    rows = [detect(model, p.read_bytes(), OUTPUT / "ssdlite") for p in paths]
    width, height = rows[-1]["image_size"]
    fx, cx = np.asarray(camera_data[-1]["cam_intrinsic"], dtype=float)[0, [0, 2]]
    if not np.isfinite([fx, cx]).all() or fx <= 0 or not 0 < cx < width:
        raise ValueError("Invalid front camera calibration")
    camera = {"W": width, "H": height, "cx": cx, "fovx": np.degrees(2 * np.arctan(width / (2 * fx)))}
    estimates = track(rows, camera, ego[0])
    detector = detector_features(estimates, width, height)
    return {"manifest_sha256": MANIFEST_SHA, "token": query["token"], "session": case["session"],
            "ego": ego.tolist(), "actual_cameras_regular": regular,
            "front_paths": [str(p) for p in paths], "front_rgb_ids": [r["rgb_id"] for r in rows],
            "published_timestamps_us": timestamps.tolist(), "selected_timestamps_us": timestamps[selected].tolist(),
            "front_image_size": [width, height], "front_calibration": {"fx": fx, "cx": cx},
            "current_detector": detector.tolist(), "track": estimates,
            "front_group": bool(detector[0] and 3.75 <= detector[1] <= 35.0)}


def preflight(roster):
    from qwen_runtime import torch
    from transformers import AutoTokenizer
    from qwen_drive.configuration_qwen_drive import QwenDriveConfig
    from qwen_drive.scene import QwenDriveProcessor

    torch.set_num_threads(1)
    cfg = QwenDriveConfig.from_pretrained(WEIGHTS, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    processor = QwenDriveProcessor(tokenizer, cfg)
    for case in roster:
        started = monotonic()
        single, natural, obs = qwen_scenes(case)
        single_inputs = processor(single, with_reasoning=True, device="cpu")
        natural_inputs = processor(natural, with_reasoning=True, device="cpu")
        expected_equal = ("history", "history_velocity", "history_acceleration", "ego_velocity", "ego_acceleration",
                          "driving_command", "nav_command")
        if any(not np.array_equal(np.asarray(getattr(single, k)), np.asarray(getattr(natural, k)))
               for k in expected_equal):
            raise ValueError("Replacing camera images changed ego or navigation features")
        if not all(len(images) == 4 and all(frame is images[-1] for frame in images)
                   for images in single.views.values()):
            raise ValueError("Current-frame repetition failed")
        candidate = {"manifest_sha256": MANIFEST_SHA, "observation": obs,
                     "single_sha256": input_signature(single_inputs), "natural_sha256": input_signature(natural_inputs),
                     "tensor_shapes": {label: {k: list(v.shape) for k, v in packet.items() if torch.is_tensor(v)}
                                       for label, packet in (("single", single_inputs), ("natural", natural_inputs))},
                     "seconds": monotonic() - started}
        write_local(target("preflight", case), candidate)
        print("preflight", case["index"], case["query"]["token"], round(candidate["seconds"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "perception"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    roster = cases()[:args.limit]
    if args.stage == "preflight":
        preflight(roster)
        return
    from world_rgb_tracker import load_model, WEIGHT

    started = monotonic()
    model = load_model(2, "ssdlite")
    binding = {"manifest_sha256": MANIFEST_SHA, "source_sha256": digest(Path(__file__)),
               "weights_sha256": digest(WEIGHT.parent / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth")}
    binding_file = OUTPUT / "perception-binding.json"
    if binding_file.exists() and read(binding_file) != binding:
        raise ValueError("Perception binding changed; archive prior outputs before rerunning")
    write_local(binding_file, binding)
    for case in roster:
        path = target("perception", case)
        if not path.exists():
            write_local(path, input_receipt(model, case))
        if (case["index"] + 1) % 8 == 0:
            print("perception", case["index"] + 1, len(roster), round(monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    main()
