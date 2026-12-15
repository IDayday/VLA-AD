"""Generate one trajectory from raw NAVSIM observations for each fixed seed."""

import argparse
from functools import lru_cache
from io import BytesIO
import math
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np
from PIL import Image
import torch

from contract import MODELS, SEEDS, TASK, WORK, read, retry, write

sys.path.insert(0, str(TASK / "code/hugsim"))
from actor import frame_at, load_model
from alpasim_driver.models.base import CameraFrame, DriveCommand, PredictionInput
from alpasim_grpc.v0.common_pb2 import PoseAtTime
from alpasim_grpc.v0.egodriver_pb2 import NavigationInstruction


CAMERAS = {
    "camera_cross_left_120fov": "CAM_L0",
    "camera_front_wide_120fov": "CAM_F0",
    "camera_cross_right_120fov": "CAM_R0",
    "camera_rear_left_70fov": "CAM_L2",
    "camera_rear_right_70fov": "CAM_R2",
    "camera_front_tele_30fov": "CAM_F0",
}
COMMANDS = ((DriveCommand.LEFT, "Turn left"), (DriveCommand.STRAIGHT, "Continue straight"),
            (DriveCommand.RIGHT, "Turn right"), (DriveCommand.STRAIGHT, "Continue straight"))
TARGETS = np.arange(1, 9) * 500_000


@lru_cache(maxsize=1)
def log(path):
    if int(np.__version__.split(".", 1)[0]) == 1:
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    return pickle.loads(retry(Path(path).read_bytes))


@lru_cache(maxsize=32)
def rgb(path, crop):
    data = retry(Path(path).read_bytes)
    with Image.open(BytesIO(data)) as source:
        image = source.convert("RGB")
        if crop is not None:
            fx, cx, cy = crop
            width, height = image.size
            crop_width = round(2 * fx * math.tan(math.radians(15)))
            crop_height = round(crop_width * height / width)
            if not (0 < crop_width <= width and 0 < crop_height <= height):
                raise ValueError(f"Cannot obtain a calibrated 30 degree crop from {path}")
            x = max(0, min(width - crop_width, round(cx - crop_width / 2)))
            y = max(0, min(height - crop_height, round(cy - crop_height / 2)))
            image = image.crop((x, y, x + crop_width, y + crop_height)).resize((width, height), Image.Resampling.BILINEAR)
        return np.array(image, dtype=np.uint8)


def pose(timestamp, translation, orientation):
    p = PoseAtTime(timestamp_us=timestamp)
    p.pose.vec.x, p.pose.vec.y, p.pose.vec.z = map(float, translation)
    p.pose.quat.w, p.pose.quat.x, p.pose.quat.y, p.pose.quat.z = map(float, orientation)
    return p


def observations(case, model_name, cameras):
    frames = log(case["raw_path"])
    index = case["frame_index"]
    if index == -1 and case.get("synthetic"):
        index, = [i for i, frame in enumerate(frames) if frame["token"] == case["token"]]
    history = frames[index-3:index+1]
    if len(history) != 4 or history[-1]["token"] != case["token"]:
        raise ValueError(f"NAVSIM frame and token disagree for {case['token']}")
    if case.get("navhard") and [f["token"] for f in history] != case["history_frame_tokens"]:
        raise ValueError(f"NAVHARD observation history differs from the official mapping: {case['token']}")
    t0 = int(history[-1]["timestamp"])
    times = [int(frame["timestamp"]) for frame in history]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"Nonmonotonic NAVSIM history for {case['token']}")
    xyz = np.array([f["ego2global_translation"] for f in history], dtype=np.float64)
    xyz -= xyz[-1].copy()
    orientations = [f["ego2global_rotation"] for f in history]
    # Recenter in float64 before the driver interpolates poses. This retains local precision.
    poses = [pose(t, v, q) for t, v, q in zip(times, xyz, orientations, strict=True)]
    if times[0] > t0 - 2_000_000:
        velocity = (xyz[1] - xyz[0]) / (times[1] - times[0])
        padded = xyz[0] + (t0 - 2_000_000 - times[0]) * velocity
        poses.insert(0, pose(t0 - 2_000_000, padded, orientations[0]))
    images = {}
    for camera in cameras:
        views = []
        for timestamp, frame in zip(times, history, strict=True):
            view = frame["cams"][CAMERAS[camera]]
            crop = None
            if camera == "camera_front_tele_30fov":
                k = np.asarray(view["cam_intrinsic"])
                crop = float(k[0, 0]), float(k[0, 2]), float(k[1, 2])
            views.append(CameraFrame(timestamp, rgb(str(Path(case["sensor_root"]) / view["data_path"]), crop)))
        if model_name == "1.5":
            views = [frame_at(views, t0 - age) for age in (300_000, 200_000, 100_000, 0)]
        images[camera] = views
    command = np.asarray(history[-1]["driving_command"])
    if command.shape != (4,) or set(command) - {0, 1} or np.count_nonzero(command) != 1:
        raise ValueError(f"Invalid NAVSIM route command for {case['token']}")
    direction, text = COMMANDS[int(command.argmax())]
    dynamic = history[-1]["ego_dynamic_state"]
    return dict(camera_images=images, command=direction, speed=float(dynamic[0]), acceleration=float(dynamic[2]),
                ego_pose_history=poses, previous_plan=None, route=None,
                navigation=NavigationInstruction(timestamp_us=t0, instruction_text=text))


def trajectory(prediction):
    if len(prediction.candidate_positions) != 1 or prediction.selected_index != 0:
        raise ValueError("Expected one generated trajectory and direct execution of candidate zero")
    times = prediction.waypoint_timestamps_us.astype(np.int64) - prediction.model_t0_us
    if times[0] > TARGETS[0] or times[-1] < TARGETS[-1] or not np.all(np.diff(times) > 0):
        raise ValueError("Alpamayo trajectory does not cover all NAVSIM sampling points")
    xy = prediction.selected_positions[:, :2]
    rotation = prediction.candidate_rotations[0]
    yaw = np.unwrap(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
    angles = np.interp(TARGETS, times, yaw)
    plan = np.column_stack((np.interp(TARGETS, times, xy[:, 0]), np.interp(TARGETS, times, xy[:, 1]),
                            (angles + math.pi) % (2 * math.pi) - math.pi))
    if not np.isfinite(plan).all():
        raise ValueError("Nonfinite NAVSIM plan")
    return plan


def run(args):
    staged = read(args.plan)
    name = staged["model"]
    seeds = tuple(staged["seeds"])
    if name not in MODELS or not set(seeds) <= set(SEEDS) or torch.cuda.device_count() != 1:
        raise ValueError("Invalid fixed policy, seed or single-PPU allocation")
    props = torch.cuda.get_device_properties(0)
    if "PPU" not in props.name:
        raise ValueError(f"Unexpected device {props.name}")
    cases = staged["cases"][args.rank::staged["ranks"]]
    reference = {}
    if "reference" in staged:
        key = staged["reference"]
        reference_plan = read(WORK / "dsw" / f"{key}.plan.json")
        directory = WORK / "dsw" / key.replace(".navhard", "-navhard")
        reference = {case["token"]: read(directory / f"{i:06}.json")
                     for i, case in enumerate(reference_plan["cases"])}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    model = load_model(name)
    begin = monotonic()
    for i, case in enumerate(cases):
        path = args.output / f"{i:06}.json"
        if path.is_file():
            old = read(path)
            if (old["token"], old["model"], old["seeds"]) != (case["token"], name, list(seeds)):
                raise ValueError(f"Existing result belongs to another case: {path}")
            continue
        inputs = observations(case, name, model.camera_ids)
        plans, forced = [], []
        for seed in seeds:
            pred = model.predict(PredictionInput(**inputs, inference_seed=seed))
            plans.append(trajectory(pred).tolist())
            forced.append(bool(getattr(model, "forced_candidates", [])))
        record = {"model": name, "token": case["token"], "seeds": seeds, "candidate_count": 1,
                  "plans": plans, "forced_action_token": forced, "device": str(props.uuid)}
        if case["token"] in reference:
            prior = reference[case["token"]]
            if prior["seeds"] != [seeds[0]]:
                raise ValueError("DSW reference must use the first fixed seed")
            error = np.asarray(plans[0]) - np.asarray(prior["plans"][0])
            xy_error = float(np.linalg.norm(error[:, :2], axis=1).max())
            yaw_error = float(np.abs((error[:, 2] + math.pi) % (2 * math.pi) - math.pi).max())
            if xy_error > 0.02 or yaw_error > 0.002 or forced[0] != prior["forced_action_token"][0]:
                raise ValueError(f"DSW and DLC policy differ at {case['token']}: {xy_error=} {yaw_error=}")
            record["dsw_comparison"] = {"max_xy_m": xy_error, "max_heading_rad": yaw_error}
        write(path, record)
        if (i + 1) % 16 == 0 or i + 1 == len(cases):
            write(args.output / "LIVE.json", {"scenes": i+1})
            print(name, args.rank, i+1, len(cases), round(monotonic()-begin, 2), flush=True)
    write(args.output / "LIVE.json", {"scenes": len(cases)})
    write(args.output / "INFERRED.json", {"status": "inferred", "device": str(props.uuid), "scenes": len(cases)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    if not args.plan.resolve().is_relative_to(WORK) or not args.output.resolve().is_relative_to(WORK):
        parser.error("Use NAVSIM task-local plans and output")
    run(args)
