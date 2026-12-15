"""Run the Qwen-Drive plugin on native PPU AlpaSim with a real NuRec scene."""

import argparse
import asyncio
from contextlib import aclosing
from datetime import datetime, timezone
from io import BytesIO
import math
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import yaml


TASK = Path(__file__).resolve().parents[1]
SHARED = Path(os.environ.get("QWEN_DRIVE_ALPAMAYO_ROOT", "/mnt/workspace/Alpamayo"))
BASELINE = SHARED / "1121-first-baselines"
TEMPLATE = BASELINE / "config/1.5"
DEFAULT_CLIP = "clipgt-026d6a39-bd8f-4175-bc61-fe50ed0403a3"
CAMERAS = ["camera_front_wide_120fov", "camera_cross_left_120fov", "camera_cross_right_120fov"]


def load(path):
    return yaml.safe_load(path.read_text())


def save(path, content):
    path.write_text(yaml.safe_dump(content, sort_keys=False))


async def evidence(path, seed):
    from alpasim_utils.logs import async_read_pb_log
    from PIL import Image

    cameras, plans = {}, 0
    session_seed = None
    async with aclosing(async_read_pb_log(str(path), raise_on_malformed=True)) as entries:
        async for entry in entries:
            kind = entry.WhichOneof("log_entry")
            if kind == "driver_session_request":
                session_seed = entry.driver_session_request.random_seed
            elif kind == "driver_camera_image":
                camera = entry.driver_camera_image.camera_image
                if camera.logical_id not in cameras:
                    with Image.open(BytesIO(camera.image_bytes)) as image:
                        if image.mode != "RGB" or not image.getbbox():
                            raise ValueError(f"Invalid RGB frame from {camera.logical_id}")
                        cameras[camera.logical_id] = list(image.size)
            elif kind == "driver_return" and entry.driver_return.trajectory.poses:
                poses = entry.driver_return.trajectory.poses
                if any(not math.isfinite(value) for pose in poses
                       for value in (pose.pose.vec.x, pose.pose.vec.y, pose.pose.quat.w)):
                    raise ValueError("Nonfinite AlpaSim driver return")
                plans += 1
    if session_seed != seed or set(cameras) != set(CAMERAS) or not plans:
        raise ValueError(f"Incomplete closed-loop evidence: {session_seed}, {cameras}, {plans}")
    return {"seed": seed, "cameras": cameras, "nonempty_driver_returns": plans}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", choices=("il", "rl"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip", default=DEFAULT_CLIP)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--steps", type=int, default=45)
    parser.add_argument("--port-base", type=int, default=19580)
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    if args.steps < 24:
        parser.error("Provide enough steps to go beyond the 2.2 s recorded warm-up")

    sys.path[:0] = [str(SHARED / "config/nurec-ppu"), str(BASELINE / "code")]
    from alpasim_wizard.ego_hoods import generate_ego_hood_banks
    from aggregate_campaign import aggregate
    from campaign import DATA, asset_path, inventories, ready, write_json
    import json
    import native_services
    from run_batch import simulate_cases

    native_services.ensure_cpu_libraries()
    native_services.PROJECT = TASK
    run = args.output.resolve()
    catalog, filtered = inventories()
    row = catalog[args.clip]
    if not ready(row):
        raise FileNotFoundError(f"Missing validated NuRec scene for {args.clip}")
    run.mkdir(parents=True, exist_ok=False)
    assets = run / "artifacts"
    assets.mkdir()
    source = asset_path(row)
    (assets / source.name).symlink_to(source)
    hoods = run / "hoods"
    overrides = generate_ego_hood_banks(
        [str(DATA / "ego-hood-transforms/public_carline.yaml")],
        str(DATA / "scenes/ego_textures/public_carline.yaml"), str(hoods),
        {args.clip: str(source)}, str(run / "ego_mask_overrides.yaml"),
    )
    if set(overrides) != {args.clip}:
        raise ValueError(f"Ego hood mapping is missing {args.clip}")

    user = load(TEMPLATE / "generated-user-config-0.yaml")
    user["scenes"] = [{
        "source": {"clip_id": args.clip, "usdz_uuid": row["uuid"]},
        "policy_start_us": "AUTO" if row["event_t0_us"] == "AUTO" else int(row["event_t0_us"]),
    }]
    user["max_rollout_retries"] = 0
    user["data_source_provider"]["usdz"].update(data_dir=str(assets), artifact_cache_size=1)
    user["prometheus"] = {"url": None, "worker_ports": [args.port_base]}
    for endpoint in user["endpoints"].values():
        if isinstance(endpoint, dict) and not endpoint.get("skip"):
            endpoint["n_concurrent_rollouts"] = 1
    nav = "recorded" if args.clip in filtered else "geometry"
    simulation = user["simulation_config"]
    simulation["nav_instruction"] = {"source": nav, "route_index_dir": str(DATA / "nav/v5_anonymized") if nav == "recorded" else None}
    simulation["ego_mask_overrides_file"] = str(run / "ego_mask_overrides.yaml")
    simulation["n_sim_steps"] = args.steps
    simulation["cameras"] = [camera for camera in simulation["cameras"] if camera["logical_id"] in CAMERAS]
    network = load(TEMPLATE / "generated-network-config.yaml")
    for name, offset in (("driver", 5), ("renderer", 6), ("physics", 7), ("controller", 8)):
        endpoint, = network[name]["endpoints"]
        endpoint.update(address=f"127.0.0.1:{args.port_base + offset}", managed=False)
    evaluation = load(TEMPLATE / "eval-config.yaml")
    evaluation["video"]["render_video"] = False
    evaluation["num_processes"] = 1
    root = Path(os.environ.get("QWEN_DRIVE_WEIGHTS", TASK.parent / "weights/Qwen-Drive-1.0-4B"))
    checkpoint = root / ("planner-sft" if args.head == "il" else "planner-rl")
    driver = {
        "host": "127.0.0.1",
        "model": {"model_type": "qwen_drive", "checkpoint_path": str(checkpoint), "device": "cuda"},
        "inference": {"use_cameras": CAMERAS, "context_length": 4, "subsample_factor": 5, "max_batch_size": 1,
                      "output_frequency_hz": 10},
        "route": {"use_waypoint_commands": True}, "output_dir": str(run / "driver"),
    }
    tag = f"qwen-{args.head}"
    save(run / "user-config.yaml", user)
    save(run / "network-config.yaml", network)
    save(run / "eval-config.yaml", evaluation)
    save(run / "driver-config.yaml", driver)
    save(run / "run_metadata.yaml", {"run_uuid": str(uuid4()), "run_name": tag, "run_dir": str(run),
                                    "run_time": datetime.now(timezone.utc).isoformat()})
    shutil.copyfile(TEMPLATE / "controller-config.yaml", run / "controller-config.yaml")
    command = [TASK / "code/run_model.sh", TASK / "code/alpasim_driver_qwen.py", run / "driver-config.yaml"]
    case = {"clip_id": args.clip, "seed": args.seed}
    with native_services.service_stack(run, user, network, command, hoods=hoods,
                                       cache=run / "cache", startup_timeout=420) as services:
        status = asyncio.run(simulate_cases({"model": tag, "navigation": nav}, [case], user, run, services, args.timeout))
    if status:
        return status
    receipt = json.loads((run / "receipts" / f"{args.clip}--{args.seed}.json").read_text())
    asl = Path(receipt["rollout_directory"]) / "rollout.asl"
    observed = asyncio.run(evidence(asl, args.seed))
    metrics = aggregate([receipt], run / "metrics", run / "eval-config.yaml")
    write_json(run / "acceptance.json", {**receipt, "evidence": observed, "metrics": metrics})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
