"""Check camera localization and archive HUGSIM trace provenance for matched worlds."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
import pickle

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as SCR
import yaml

from feedback_data import save_arrays, save_json
from world_pair_build import CAMERAS, OUT, VISIBILITY_DELTA, world_images
from world_pair_physics import DT, actor_states, library

RIG_VIEWS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
PADDING_PX = 8


def pose(euler, xyz, degrees):
    matrix = np.eye(4)
    matrix[:3, :3] = SCR.from_euler("XYZ", euler, degrees=degrees).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


@lru_cache(maxsize=4)
def camera_model(path):
    cfg = yaml.safe_load(Path(path).read_text())
    rect_cfg = cfg.get("cam_rect")
    rect = np.eye(4) if rect_cfg is None else pose(rect_cfg["rot"], rect_cfg["trans"], True)
    edges = {}
    for name in RIG_VIEWS:
        cam = cfg["cams"][name]
        ext = cam["extrinsics"]
        edges[name] = pose(ext["v2c_rot"], ext["v2c_trans"], True)
    return cfg["cams"], {name: edges["CAM_FRONT"] @ np.linalg.inv(edge) @ rect
                         for name, edge in edges.items()}


@lru_cache(maxsize=96)
def gaussian_extent(path):
    """Use the dynamic checkpoint's local points and actual ground-level origin."""
    import torch

    torch.set_num_threads(1)
    original, _ = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    xyz = original[1].detach().numpy()
    raw_opacity = original[7].detach().numpy()[:, 0]
    # Approximate the visible object shape with robust high-support point extrema.
    plausible = xyz[raw_opacity > np.log(1 / 254)]
    low, high = np.quantile(plausible, [0.001, 0.999], axis=0)
    return tuple(tuple(v) for v in zip(low, high, strict=True))


def actor_box_project(world, actor, view, extent):
    x, y, z, _, _, _, yaw = actor
    to_world = SCR.from_euler("y", -yaw - np.pi / 2).as_matrix()
    xyz = np.asarray(list(product(*extent))) @ to_world.T + np.array([-y, -z, x])
    cams, c2front = camera_model(world["camera_cfg"])
    info = cams[view]["intrinsics"]
    obs = world["nonvisual"]["ego_observation"]["ego_box"]
    ego = pose(world["yaml"]["start_euler"], (-obs[1], -obs[2], obs[0]), True)
    camera = ego @ c2front[view]
    in_camera = np.column_stack((xyz, np.ones(len(xyz)))) @ np.linalg.inv(camera).T
    on_camera = in_camera[:, 2] > 0.05
    n = on_camera.sum()
    if not n:
        return None
    if n < len(in_camera):
        return [0, 0, info["W"], info["H"]]
    fx = info["W"] / (2 * np.tan(np.radians(info["fovx"]) / 2))
    fy = info["H"] / (2 * np.tan(np.radians(info["fovy"]) / 2))
    px = fx * in_camera[:, 0] / in_camera[:, 2] + info["cx"]
    py = fy * in_camera[:, 1] / in_camera[:, 2] + info["cy"]
    x0, y0 = np.maximum(np.floor([px.min(), py.min()]) - PADDING_PX, 0).astype(int)
    x1, y1 = np.minimum(np.ceil([px.max(), py.max()]) + PADDING_PX,
                        [info["W"], info["H"]]).astype(int)
    return [int(x0), int(y0), int(x1), int(y1)] if x0 < x1 and y0 < y1 else None


def rgb_localization(left, right, world, initial_actor, extent):
    result = {}
    for rgb_left, rgb_right, view, label in zip(left, right, RIG_VIEWS, CAMERAS, strict=True):
        delta = np.max(cv2.absdiff(rgb_left, rgb_right), axis=2)
        box = actor_box_project(world, initial_actor, view, extent)
        valid = np.ones(delta.shape, dtype=bool)
        if box is not None:
            x0, y0, x1, y1 = box
            valid[y0:y1, x0:x1] = False
        outside = delta[valid]
        result[label] = {
            "padded_projected_box_xyxy": box,
            "changed_any_pixels_outside": int(np.count_nonzero(outside)),
            "changed_gt2_pixels_outside": int(np.count_nonzero(outside > VISIBILITY_DELTA)),
            "changed_gt2_pixels_total": int(np.count_nonzero(delta > VISIBILITY_DELTA)),
            "outside_size_px": int(len(outside)),
        }
    return result


def _trace(world):
    source = world["sample_slots"][0][1]["actor_pose_trace"]
    with Path(source).open("rb") as f:
        frames = pickle.load(f)[0]["frames"]
    samples = []
    for frame in frames:
        if frame["time_stamp"] > 5:
            break
        samples.append({"time_s": frame["time_stamp"], "objects": frame["obj_boxes"]})
    if not samples or samples[0]["time_s"] != DT or len(samples[0]["objects"]) != 1:
        raise ValueError(f"Expected an observed one-actor trace for {world['scenario']}")
    return source, samples


def build(out=OUT):
    cv2.setNumThreads(1)
    worlds, pairs = library(out)
    cases = [p for p in pairs.values() if p["config_exact"] and p["classification"] == "empty_vs_single"]
    actor_ids, constant, rows = [], [], []
    steps = np.arange(21)
    for pair in cases:
        lhs, rhs = [worlds[i] for i in pair["world_indices"]]
        src, recorded = _trace(rhs)
        row = {"pair_id": pair["pair_id"], "treatment": rhs["scenario"],
               "controller": pair["added_actor"]["planner"], "recorded_actor_source": src,
               "first_executed_boxes": recorded, "pose_units": ["x_forward_m", "y_left_m", "z_up_m",
                                                               "width_m", "length_m", "height_m", "yaw_ccw_rad"],
               "paired_control_actor_count": 0}
        if pair["added_actor"]["planner"] == "ConstantPlanner":
            states = actor_states(rhs, steps)[:, 0]
            initial = states[0]
            row["initial_rendered_box"] = initial.tolist()
            row["first_rendered_time_s"] = 0
            extent = gaussian_extent(pair["added_actor"]["model_checkpoint"])
            row["gaussian_local_extent_m"] = extent
            row["localization"] = rgb_localization(world_images(lhs), world_images(rhs), rhs, initial, extent)
            actor_ids.append(pair["pair_id"])
            constant.append(states)
        rows.append(row)
    localized = [r for r in rows if "localization" in r]
    exact_outside = sum(sum(v["changed_any_pixels_outside"] for v in row["localization"].values()) == 0
                        for row in localized)
    strong_outside = sum(sum(v["changed_gt2_pixels_outside"] for v in row["localization"].values()) == 0
                         for row in localized)
    total_extra = sum(v["changed_gt2_pixels_outside"] for row in localized for v in row["localization"].values())
    total_support = sum(v["changed_gt2_pixels_total"] for row in localized for v in row["localization"].values())
    orig_position, orig_heading = [], []
    for row, predicted in zip(localized, constant, strict=True):
        t = np.asarray([a["time_s"] for a in row["first_executed_boxes"]])
        observed = np.asarray([a["objects"][0] for a in row["first_executed_boxes"]])
        replay = predicted[np.rint(t / DT).astype(int)]
        orig_position.append(float(np.abs(observed[:, :3] - replay[:, :3]).max()))
        angle = observed[:, 6] - replay[:, 6]
        orig_heading.append(float(np.abs(np.arctan2(np.sin(angle), np.cos(angle))).max()))
    frame_extent_fraction = [
        1 - v["outside_size_px"] / (a["rgb"][cam]["height"] * a["rgb"][cam]["width"])
        for row in localized for cam, v in row["localization"].items() if v["changed_gt2_pixels_total"]
        for a in (pairs[row["pair_id"]],)
    ]
    summary = {"pairs": len(cases), "constant_trajectories": len(constant),
               "zero_pixel_difference_outside_projected_box": exact_outside,
               "zero_gt2_pixel_difference_outside_projected_box": strong_outside,
               "gt2_support_outside_fraction_pooled": total_extra / total_support,
               "actor_position_abs_max_delta_m": max(orig_position),
               "actor_yaw_abs_max_delta_rad": max(orig_heading),
               "projected_box_fraction_median_for_visible_views": float(np.median(frame_extent_fraction)),
               "padded_projected_box": {"extra_pixels": PADDING_PX, "gaussian_center_quantiles": [0.001, 0.999],
                                        "minimum_gaussian_opacity": 1 / 255}}
    save_arrays(out / "constant_actor_traces.npz", pair_id=np.asarray(actor_ids), time_s=steps * DT,
                box=np.stack(constant), columns=np.asarray(rows[0]["pose_units"]))
    save_json(out / "visual_and_actor_evidence.json", {"summary": summary, "rows": rows})
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    build(p.parse_args().output)
