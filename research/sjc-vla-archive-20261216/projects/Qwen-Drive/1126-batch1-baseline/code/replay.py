"""Rebuild any saved decision and optionally extract arbitrary VLM layer/token positions."""

import argparse
import asyncio
from contextlib import aclosing
import gzip
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image
from safetensors.torch import save_file

from audit import RecordedPolicy
from batch_contract import RESOURCES, atomic, read, write


def nav_scene(row):
    from nav_input import load_scene

    query = read(RESOURCES / "nav-queries.json")[row["query"]]
    scene, _ = load_scene(query)
    return scene


def hug_scene(rows, row, archive):
    from hug_capture import rgb_path
    from hugsim_actor import HUG_CAMERAS, History

    history = History()
    end = row["decision_step"]
    with zipfile.ZipFile(archive) as frames:
        for i, item in enumerate(rows[max(0, end - 7):end + 1], max(0, end - 7)):
            if i != item["decision_step"]:
                raise ValueError("HUGSIM trace has a gap")
            images = {}
            for camera in HUG_CAMERAS:
                with Image.open(BytesIO(frames.read(rgb_path(camera, item["timestamp_us"])))) as image:
                    images[camera] = np.array(image)
            scene = history.scene(images, item["input"]["ego_observation"])
    return scene


async def alpa_scene(row, asl):
    from alpasim_driver_qwen import QwenAlpaSim
    from alpa_capture import NAVIGATION_RECIPE, native_command
    from alpasim_utils.logs import async_read_pb_log

    index = row["input"]
    camera_id = index["camera_ids"]
    camera_index = {(camera_id[view], stamp) for view, times in index["camera_timestamps_us"].items()
                    for stamp in times}
    camera_bytes, poses = {}, {}
    nav = ""
    v5 = None
    pose_times = set(index["pose_timestamps_us"])
    step = 0
    async with aclosing(async_read_pb_log(str(asl), raise_on_malformed=True)) as stream:
        async for entry in stream:
            kind = entry.WhichOneof("log_entry")
            if kind == "driver_camera_image":
                frame = entry.driver_camera_image.camera_image
                key = frame.logical_id, frame.frame_end_us
                if key in camera_index:
                    camera_bytes[key] = frame.image_bytes
            elif kind == "driver_ego_trajectory":
                poses.update((pose.timestamp_us, pose) for pose in entry.driver_ego_trajectory.trajectory.poses
                             if pose.timestamp_us in pose_times)
            elif kind == "navigation_instruction":
                v5 = entry.navigation_instruction
                nav = v5.instruction_text
            elif kind == "driver_return" and entry.driver_return.trajectory.poses:
                if step == row["decision_step"]:
                    break
                step += 1
    if camera_bytes.keys() != camera_index or poses.keys() != pose_times or nav != index["navigation_v5"]:
        raise ValueError("ASL inputs differ from the saved AlpaSim decision index")
    cameras = {}
    for view, timestamps in index["camera_timestamps_us"].items():
        camera = camera_id[view]
        images = []
        for timestamp in timestamps:
            with Image.open(BytesIO(camera_bytes[camera, timestamp])) as image:
                images.append((timestamp, np.array(image)))
        cameras[camera] = images
    observation = SimpleNamespace(camera_images=cameras, ego_pose_history=[
        poses[timestamp] for timestamp in index["pose_timestamps_us"]])
    distance = None
    if index.get("navigation_recipe") == NAVIGATION_RECIPE:
        distance = v5.debug_info.remaining_distance_m if nav else None
        if distance != index["navigation_remaining_distance_m"] or (
                nav and v5.debug_info.status != index["navigation_status"]):
            raise ValueError("V5 navigation metadata differs from the original decision")
    scene, _, _ = QwenAlpaSim(None)._scene(observation, native_command(
        nav, remaining_distance_m=distance, speed_mps=index.get("navigation_speed_mps")))
    return scene


def positions(arg):
    layer, token = arg.split(":")
    return int(layer), token if token == "last" else int(token)


def run(spec, policies):
    source = Path(spec["trace"])
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt") as stream:
        rows = list(map(json.loads, stream))
    row, = [row for row in rows if row["sample_id"] == spec["sample_id"]]
    if row["sample_id"].startswith("navsim/"):
        scene = nav_scene(row)
    elif row["sample_id"].startswith("hugsim/"):
        scene = hug_scene(rows, row, spec["input_stream"])
    else:
        scene = asyncio.run(alpa_scene(row, spec["input_stream"]))
    head = row["model"]
    if head not in policies:
        policies[head] = RecordedPolicy(head)
    policy = policies[head]
    locations = tuple(positions(arg) for arg in spec.get("positions", ()))
    result, vectors = policy.recorded(scene, (row["action_seed"],), locations=locations,
        force=row["generated_token_ids"], max_new_tokens=row["generation_token_limit"],
        force_noise=row.get("expert_noise"))
    plan, turn = result[head, row["action_seed"]]
    fields = ("processed_input_sha256", "assistant_text", "reasoning", "generated_token_ids",
              "closed_assistant_token_ids", "cache_length", "last_valid_token_index",
              "mrope_anchor", "expert_noise_sha256")
    mismatches = [field for field in fields if row[field] != turn[field]]
    if mismatches or not np.array_equal(plan, row["native_trajectory"]):
        raise ValueError(f"Exact replay mismatch {row['sample_id']}: {mismatches}, native trajectory max abs "
                         f"{np.abs(plan - np.asarray(row['native_trajectory'])).max()}")
    if vectors and spec.get("output"):
        tensors = {f"layer.{layer}.token.{token}.{name}": tensor.cpu().contiguous()
                   for (layer, token), values in vectors.items() for name, tensor in values.items()}
        with atomic(Path(spec["output"])) as temp:
            save_file(tensors, str(temp), metadata={"sample_id": row["sample_id"]})
    print(row["sample_id"], "exact replay", flush=True)
    return {"sample_id": row["sample_id"], "verified": fields, "native_trajectory_exact": True,
            "extracted_positions": [list(loc) for loc in vectors]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    policies = {}
    write(args.receipt, [run(spec, policies) for spec in read(args.requests)])


if __name__ == "__main__":
    main()
