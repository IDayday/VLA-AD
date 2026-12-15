"""Render slow/fast native Gaussian histories with an invariant focal image."""

import argparse
import fcntl
import gc
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from qwen_cohort import PILOT, digest, read, write_local
from world_motion_inputs import MANIFEST, ROOT, WORLDS, cases_across_manifests
from world_view_inputs import CAMERAS, require
from world_view_render import check_input, configure, detect_collision, dynamic_extent, pixel_comparison, projected_actor_bbox
from world_view_render import renderer_metadata, restore_ego, rigid_camera, start_environment, timed_observation


class NativePoseRejected(ValueError):
    """The native environment rejects an otherwise valid experimental prefix."""


def actor_matrix(env, box, mount_height):
    """Lift an exogenous world IMU box to the native HUGSIM Gaussian transform."""
    x, y, _, _, _, _, yaw = box
    a, b = -y, x
    native = np.eye(4)
    native[:3, :3] = Rotation.from_euler("y", -yaw - np.pi / 2).as_matrix()
    native[:3, 3] = [a, env.planner.ground_height(a, b) + mount_height, b]
    return native.astype(np.float32)


def native_actor(env, name, actor_box, mount_height):
    import torch

    pose = actor_matrix(env, actor_box, mount_height)
    env.render_kwargs["planning"] = [{name: torch.as_tensor(pose, dtype=torch.float32, device="cuda")}, {}]
    observed, = env.objs_list
    actual, expected = np.asarray(observed), np.asarray(actor_box)
    orientation_error = abs(np.angle(np.exp(1j * (actual[6] - expected[6]))))
    require(np.max(np.abs(actual[:2] - expected[:2])) < 2e-4 and orientation_error < 1e-6
            and np.array_equal(actual[3:6], expected[3:6]), "Native actor projection changed its locked geometry")
    return pose, observed


def render_motion(core, case, output, environment):
    import cv2
    import torch
    from world_pair_build import VISIBILITY_DELTA, rgb_metrics

    cv2.setNumThreads(1)
    wrapper, setup_s, model = environment
    if setup_s == 0:
        torch.cuda.reset_peak_memory_stats()
    env = wrapper.unwrapped
    started = perf_counter()
    actor, = env.render_kwargs["dynamic_gaussians"]
    extent = dynamic_extent(env)
    exposures = []
    zipped = output / "frames.zip"
    with zipfile.ZipFile(zipped, "x", compression=zipfile.ZIP_STORED) as sink:
        for step, state in enumerate(case["ego_states_prefix"]):
            restore_ego(env, state, case["steering"] if step == case["decision_step"] else 0.0)
            ego_pose = env.ego.tolist()
            cameras = rigid_camera(env)
            rendered, boxes, matrices, time_s = {}, {}, {}, {}
            for world in WORLDS:
                expected = case["actor_boxes_prefix"][world][step]
                pose, boxes[world] = native_actor(env, actor, expected, case["actor_asset_mount_height"])
                supplied_z = case["actor_boxes_world_z_expected"]
                if supplied_z is not None:
                    require(abs(boxes[world][2] - supplied_z[world][step]) < 2e-4,
                            "Supplied actor height does not match the native scene ground")
                matrices[world] = pose.tolist()
                check_input(env, state)
                contact = detect_collision(env)
                if any(contact):
                    raise NativePoseRejected(f"Historical {world} contact at step {step}: {contact}")
                rc, distance = env.route_completion
                if rc >= 1 or distance > 10:
                    raise NativePoseRejected(f"Historical pose already outside live route at step {step}")
                if step in case["exposure_steps"]:
                    require(env.ego.tolist() == ego_pose and rigid_camera(env) == cameras, "Between-world camera moved")
                    # Both worlds invoke the original rasterizer even at the identical focal state.
                    rendered[world], time_s[world] = timed_observation(env)
            if step not in case["exposure_steps"]:
                continue
            comparisons = {}
            encode_started = perf_counter()
            for camera in CAMERAS:
                left, right = (rendered[w][camera] for w in WORLDS)
                metrics, support = rgb_metrics(left, right)
                projected = {w: projected_actor_bbox(cameras[camera], matrices[w], extent) for w in WORLDS}
                outside = support > VISIBILITY_DELTA
                for bbox in projected.values():
                    if bbox is not None:
                        x0, y0, x1, y1 = bbox
                        outside[y0:y1, x0:x1] = False
                comparisons[camera] = {
                    "traffic_intervention": pixel_comparison(left, right),
                    "visible_support": metrics, "native_projected_actor_bboxes": projected,
                    "changed_gt2_pixels_outside_actor_pose_union": int(outside.sum()),
                }
                for world in WORLDS:
                    encoded = BytesIO()
                    Image.fromarray(rendered[world][camera]).save(encoded, format="PNG", compress_level=1)
                    sink.writestr(f"{world}/{camera}/{step * 250_000}.png", encoded.getvalue())
            exposures.append({"step": step, "time_us": step * 250_000, "ego_se3": ego_pose, "cameras": cameras,
                              "actor_se3_by_world": matrices, "actor_boxes_by_world": boxes,
                              "pixel_differences": comparisons, "render_three_cameras_seconds_by_world": time_s,
                              "png_encode_and_write_s": perf_counter() - encode_started})
    require([row["step"] for row in exposures] == case["exposure_steps"], "Incomplete temporal history")
    current, history = exposures[-1], exposures[:-1]
    exact_pose = current["actor_se3_by_world"]["slow"] == current["actor_se3_by_world"]["fast"]
    exact_pixels = all(row["traffic_intervention"]["changed_pixels"] == 0
                       for row in current["pixel_differences"].values())
    history_visible = [any(row["visible_support"]["visible_rgb_change"] for row in frame["pixel_differences"].values())
                       for frame in history]
    first_exact = (history[0]["actor_se3_by_world"]["slow"] == history[0]["actor_se3_by_world"]["fast"]
                   and all(row["traffic_intervention"]["changed_pixels"] == 0
                           for row in history[0]["pixel_differences"].values()))
    if case["history_profile"] == "equal_endpoints":
        visible_history = first_exact and all(history_visible[1:])
    else:
        visible_history = any(history_visible)
    return {
        "case_id": case["id"], "pair_id": case["pair_id"], "world_labels": list(WORLDS),
        "history_profile": case["history_profile"], "parent_id": case["parent_id"],
        "frames_sha256": digest(zipped), "actor_speed_m_s": case["speed_m_s"], "shared_ego_history": True,
        "all_historical_physical_contacts_excluded": True, "exposures": exposures,
        "focal_actor_pose_exact": exact_pose, "current_rgb_exact": exact_pose and exact_pixels,
        "first_rgb_exact": first_exact, "history_visible_by_exposure": history_visible,
        "temporal_history_visible": visible_history, "accepted_visual_twin": exact_pose and exact_pixels and visible_history,
        "first_input_timing_us": current["time_us"], "runtime": renderer_metadata(model, case, core),
        "setup_seconds": setup_s, "render_and_verify_seconds": perf_counter() - started,
        "method": "Native static scene and Gaussian actor rasterizer with exogenous constant-speed body poses",
    }


def render_group(core, group, output):
    import torch

    environment = None
    try:
        for case in group:
            final = output / case["id"]
            case_sha = sha256(json.dumps(case, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            with (output / f".{case['id']}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if (final / "RENDER_FAILED.json").is_file():
                    failed = read(final / "RENDER_FAILED.json")
                    require(failed["case_sha256"] == case_sha, "Rejected temporal case identity changed")
                    print(f"{case['id']}: already excluded by native physical prefix checks", flush=True)
                    continue
                if final.exists():
                    receipt = read(final / "RENDER.json")
                    require(receipt["case_sha256"] == case_sha
                            and receipt["frames_sha256"] == digest(final / "frames.zip"), "Temporal exposures changed")
                else:
                    if environment is None:
                        scratch = PILOT / "tmp/world-motion/scenes" / case["pair_id"]
                        torch.cuda.reset_peak_memory_stats()
                        environment = start_environment(core, case, scratch)
                    staging = Path(mkdtemp(prefix=f".{case['id']}-", dir=output))
                    try:
                        receipt = render_motion(core, case, staging, environment)
                        receipt["case_sha256"] = case_sha
                        receipt["motion_source"] = {
                            str(path): digest(path) for path in (
                                Path(__file__), Path(__file__).with_name("world_motion_inputs.py"),
                                Path(__file__).with_name("world_view_render.py"),
                            )}
                        write_local(staging / "RENDER.json", receipt)
                        staging.replace(final)
                    except NativePoseRejected as error:
                        (staging / "frames.zip").unlink(missing_ok=True)
                        write_local(staging / "RENDER_FAILED.json", {
                            "case_id": case["id"], "pair_id": case["pair_id"], "case_sha256": case_sha,
                            "reason": str(error),
                        })
                        staging.replace(final)
                        environment = environment[0], 0.0, environment[2]
                        print(f"{case['id']}: excluded by native physical prefix checks: {error}", flush=True)
                        continue
                    finally:
                        if staging.exists():
                            shutil.rmtree(staging)
                    environment = environment[0], 0.0, environment[2]
                print(f"{case['id']}: independent focal renders exact={receipt['current_rgb_exact']} "
                      f"history visibly distinct={receipt['temporal_history_visible']}", flush=True)
    finally:
        if environment is not None:
            environment[0].close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind one explicitly assigned GPU")
    groups = cases_across_manifests(args.manifest or [MANIFEST], args.cases, args.rank, args.shards)
    if not groups:
        return
    import qwen_hugsim as core

    configure(core, args.rank, "world-motion")
    output = ROOT / "rendered"
    output.mkdir(parents=True, exist_ok=True)
    import torch

    for group in groups:
        render_group(core, group, output)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
