"""Export causal camera, ego and action inputs for the frozen clearance transfer."""

import argparse
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from PIL import Image

from navsim_motion_inputs import MANIFEST_SHA, OUTPUT, VARIANTS, cases, check_observation, observations, target
from policy import yaw_from_quaternion
from motion_template_track import measure
from qwen_cohort import digest, read, write_local

TARGET_SIZE = (800, 450)
SPEED_FIELDS = ("speed_last2_mps", "speed_linear_mps", "speed_quadratic_mps")
STATIC_NAMES = ("speed_mps", "right_positive_steering_rad", "acceleration_mps2", "speed_0p5s_ago_mps",
                "speed_1s_ago_mps", "speed_1p5s_ago_mps", "found_vehicle", "width_depth_m", "box_cx_fraction",
                "box_cy_fraction", "box_width_fraction", "box_height_fraction")


def camera_forward_ground_point(ray_cam, camera_to_ego, origin):
    ray = camera_to_ego @ ray_cam
    if ray[2] >= -1e-7 or origin[2] <= 0:
        return None
    xy = origin[:2] + (-origin[2] / ray[2]) * ray[:2]
    return xy.tolist() if np.isfinite(xy).all() and xy[0] > 0 else None


def geometry(frame, track, size):
    """Use published intrinsics at 800x450 and retain a calibrated ground-plane diagnostic."""
    width, height = TARGET_SIZE
    rx, ry = width / size[0], height / size[1]
    native = frame["cams"]["CAM_F0"]
    k = np.diag([rx, ry, 1.0]) @ np.asarray(native["cam_intrinsic"], dtype=float)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    if k.shape != (3, 3) or not np.isfinite(k).all() or not min(fx, fy) > 0:
        raise ValueError("Invalid public CAM_F0 intrinsics")
    intrinsics = {"W": width, "H": height, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                  "fovx": 2 * np.arctan(width / (2 * fx)), "fovy": 2 * np.arctan(height / (2 * fy))}
    box_scale = np.array([rx, ry, rx, ry])
    scaled_track = {"found": track["found"], "focal_box": None, "track_boxes": [None] * 4}
    diagnostics = {"rectified_image_forward_left_m": None, "raw_distorted_image_forward_left_m": None}
    if track["found"]:
        scaled_track["track_boxes"] = [None if b is None else np.asarray(b) * box_scale for b in track["track_boxes"]]
        scaled_track["focal_box"] = np.asarray(track["focal_box"]) * box_scale
        x0, _, x1, y1 = scaled_track["focal_box"]
        pixel = np.array([(x0 + x1) * 0.5, y1])
        l2e = np.asarray(frame["lidar2ego"], dtype=float)
        camera_to_ego = l2e[:3, :3] @ np.asarray(native["sensor2lidar_rotation"], dtype=float)
        origin = l2e[:3, :3] @ np.asarray(native["sensor2lidar_translation"], dtype=float) + l2e[:3, 3]
        distortion = np.asarray(native["distortion"], dtype=float)
        ray_pinhole = np.linalg.solve(k, np.r_[pixel, 1.0])
        undistorted = cv2.undistortPoints(pixel.reshape(1, 1, 2), k, distortion).reshape(2)
        diagnostics = {"rectified_image_forward_left_m": camera_forward_ground_point(ray_pinhole, camera_to_ego, origin),
                       "raw_distorted_image_forward_left_m": camera_forward_ground_point(
                           np.r_[undistorted, 1.0], camera_to_ego, origin),
                       "camera_origin_ego_m": origin.tolist(), "distortion": distortion.tolist(),
                       "bbox_bottom_centre_xy_px": pixel.tolist()}
    return intrinsics, scaled_track, diagnostics


def public_observation(case, perception):
    frames, timestamps, _, selected, _ = observations(case["query"])
    check_observation(case, frames, timestamps)
    chosen = [frames[i] for i in selected]
    clock = timestamps[selected]
    if clock.tolist() != perception["selected_timestamps_us"] or chosen[-1]["token"] != case["query"]["token"]:
        raise ValueError("Texture inputs do not match the accepted detector time slots")
    expected_paths = [str(Path(case["query"]["sensor_root"]) / r["cams"]["CAM_F0"]["data_path"]) for r in chosen]
    if expected_paths != perception["front_paths"]:
        raise ValueError("Texture frames do not match accepted detector images")
    xy = np.asarray([f["ego2global_translation"][:2] for f in chosen], dtype=float)
    heading = yaw_from_quaternion(*chosen[-1]["ego2global_rotation"])
    distance_m = (xy - xy[-1]) @ np.array([np.cos(heading), np.sin(heading)])
    relative_seconds = (clock - clock[-1]) * 1e-6
    return chosen[-1], distance_m, relative_seconds, expected_paths


def receipt(case):
    perception_file = target("perception", case)
    menu_file = target("menu", case)
    perception, menu = read(perception_file), read(menu_file)
    token = case["query"]["token"]
    if (perception["token"] != token or menu["token"] != token or menu["perception_sha256"] != digest(perception_file)
            or perception["manifest_sha256"] != MANIFEST_SHA or menu["manifest_sha256"] != MANIFEST_SHA):
        raise ValueError("Approved perception or menu receipt changed")
    static = np.r_[perception["ego"], perception["current_detector"]]
    paths = np.asarray(menu["track_states"], dtype=float)[:, :, :3]
    if static.shape != (12,) or paths.shape != (2, 17, 3) or not np.isfinite(static).all() or not np.isfinite(paths).all():
        raise ValueError("Invalid source-compatible clearance inputs")
    if not np.array_equal(static, np.asarray(menu["static"])[np.r_[0:6, 22:28]]):
        raise ValueError("The clearance static camera and ego features changed")
    track = perception["track"]
    frame, distance_m, relative_seconds, image_paths = public_observation(case, perception)
    intrinsics, scaled_track, ground = geometry(frame, track, perception["front_image_size"])
    if track["found"]:
        images = []
        for path in image_paths:
            with Image.open(path) as image:
                if list(image.size) != perception["front_image_size"]:
                    raise ValueError("Camera image geometry changed within observation")
                pixels = np.asarray(image.convert("RGB"))
            images.append(cv2.resize(pixels, TARGET_SIZE, interpolation=cv2.INTER_AREA))
    else:
        images = []
    measured = measure(images, scaled_track, intrinsics, distance_m, relative_seconds)
    return {"token": token, "session": case["session"], "static12": static.tolist(),
            "candidate_local_xy_yaw_17": paths.tolist(), "central_front_vehicle_detected": bool(track["found"]),
            "no_front_vehicle_detected": not track["found"], "physical_applicability": perception["front_group"],
            "ssdlite_history_speed_mps": {k: track.get(k) for k in SPEED_FIELDS},
            "camera_geometry": {"resized_pinhole": intrinsics, "flat_ground_calibrated_two_image_models": ground,
                                "raw_image_size": perception["front_image_size"], "source_priors_m": [1.8, 1.5, 1.5]},
            "texture": measured, "front_rgb_ids": perception["front_rgb_ids"],
            "perception_sha256": digest(perception_file), "menu_sha256": digest(menu_file)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Exercise the first four frozen inputs")
    args = parser.parse_args()
    start = monotonic()
    roster = cases()[:4] if args.smoke else cases()
    rows = []
    for i, case in enumerate(roster, 1):
        rows.append(receipt(case))
        if i % 16 == 0 or i == len(roster):
            print(f"Clearance inputs {i}/{len(roster)} elapsed={monotonic() - start:.2f}s", flush=True)
    out = OUTPUT / ("clearance-inputs-smoke.json" if args.smoke else "clearance-inputs.json")
    source_files = [Path(__file__), Path(__file__).with_name("motion_template_track.py"),
                    Path(__file__).with_name("navsim_motion_inputs.py")]
    write_local(out, {"schema": "navsim_motion_clearance_v1", "manifest_sha256": MANIFEST_SHA,
                      "code_sha256": {p.name: digest(p) for p in source_files}, "complete": not args.smoke,
                      "static12_feature_names": list(STATIC_NAMES), "candidate_names": list(VARIANTS[:2]),
                      "candidate_times_s": (np.arange(17) * 0.25).tolist(), "candidate_frame": "x forward, y left, yaw ccw radians",
                      "speed_fields": list(SPEED_FIELDS), "rows": rows})


if __name__ == "__main__":
    main()
