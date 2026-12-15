"""Run resident Qwen-Drive AlpaSim rollouts on one allocated PPU."""

import argparse
import asyncio
from contextlib import aclosing
import json
from pathlib import Path
import subprocess
import sys

import yaml

from batch_contract import (
    ALPAMAYO, BASELINE, HEADS, INTEGRATION, RESOURCES, SEEDS, TASK, WEIGHTS, read, sha256, write,
)

TEMPLATE = BASELINE / "config/1.5"
CAMERAS = ("camera_front_wide_120fov", "camera_cross_left_120fov", "camera_cross_right_120fov")


def configs(head, run, cases, steps, base_port):
    from campaign import DATA, asset_path
    from alpasim_wizard.ego_hoods import generate_ego_hood_banks
    from run_batch import prepare_worker, save_yaml

    population = {row["clip_id"]: row for row in read(RESOURCES / "alpasim.json")}
    scenes = {row["clip_id"]: population[row["clip_id"]] for row in cases}
    # Build the mask overrides from the same V5 assets and public texture recipe.
    # prepare_worker serves banks already staged by the original campaign.
    overrides = generate_ego_hood_banks(
        [str(DATA / "ego-hood-transforms/public_carline.yaml")],
        str(DATA / "scenes/ego_textures/public_carline.yaml"), str(run / "hood-audit"),
        {clip: str(asset_path(row)) for clip, row in scenes.items()}, str(run / "hood-audit.yaml"),
    )
    if overrides.keys() != scenes.keys():
        raise ValueError("Invalid hood mapping for AlpaSim")
    config_hashes = read(RESOURCES / "asset-binding.json")["source_sha256"]
    plan = {"model": "1.5", "navigation": "recorded", "cases": cases, "scenes": scenes,
            "hoods": overrides, "configs": {path.name: config_hashes[str(path)]
                for path in sorted(TEMPLATE.glob("*.yaml"))}}
    if steps is not None:
        plan["smoke_steps"] = steps
    user, network, _ = prepare_worker(plan, cases, run, base_port)
    simulation = user["simulation_config"]
    simulation["cameras"] = [camera for camera in simulation["cameras"] if camera["logical_id"] in CAMERAS]
    save_yaml(run / "user-config.yaml", user)
    driver = {"host": "127.0.0.1", "model": {"model_type": "qwen_drive",
              "checkpoint_path": str(WEIGHTS / ("planner-sft" if head == "il" else "planner-rl")),
              "device": "cuda", "image_decode_device": "cpu"},
              "inference": {"use_cameras": list(CAMERAS), "context_length": 4, "subsample_factor": 5,
                            "max_batch_size": 1, "output_frequency_hz": 10},
              "route": {"use_waypoint_commands": False}, "trajectory_optimizer": {"enabled": False},
              "output_dir": str(run / "driver")}
    config = run / "driver-config.yaml"
    save_yaml(config, driver)
    command = [INTEGRATION / "code/run_model.sh", TASK / "code/alpa_capture.py", config, run / "inference"]
    return user, network, command


async def verify_rollout(run, receipt):
    from alpasim_utils.logs import async_read_pb_log

    rollout_dir = Path(receipt["rollout_directory"])
    asl = rollout_dir / "rollout.asl"
    record = run / "inference" / f"{receipt['rollout_uuid']}.jsonl"
    rows = [json.loads(line) for line in record.read_text().splitlines()]
    cameras, ego, returns, sessions = set(), set(), [], []
    async with aclosing(async_read_pb_log(str(asl), raise_on_malformed=True)) as entries:
        async for entry in entries:
            kind = entry.WhichOneof("log_entry")
            if kind == "driver_camera_image":
                frame = entry.driver_camera_image.camera_image
                cameras.add((frame.logical_id, frame.frame_end_us))
            elif kind == "driver_ego_trajectory":
                ego.update(pose.timestamp_us for pose in entry.driver_ego_trajectory.trajectory.poses)
            elif kind == "driver_return" and entry.driver_return.trajectory.poses:
                returns.append(entry.driver_return)
            elif kind == "driver_session_request":
                sessions.append(entry.driver_session_request.random_seed)
    if not rows or sessions != [receipt["seed"]] or len(returns) != len(rows):
        raise ValueError("AlpaSim ASL and inference trace coverage disagree")
    for index, (row, response) in enumerate(zip(rows, returns, strict=True)):
        ids = row["input"]["camera_ids"]
        times = row["input"]["camera_timestamps_us"]
        if (row["decision_step"] != index or row["action_seed"] != receipt["seed"] + index
                or not {(ids[k], ts) for k, v in times.items() for ts in v} <= cameras
                or not set(row["input"]["pose_timestamps_us"]) <= ego
                or [p.timestamp_us for p in response.trajectory.poses] !=
                   [row["camera_anchor_us"] + i * 100_000 for i in range(51)]):
            raise ValueError(f"Incomplete replay evidence for {record}:{index + 1}")
    return {"rollout": str(asl), "inference": str(record), "decisions": len(rows),
            "inference_sha256": sha256(record), "rollout_sha256": sha256(asl)}


def finish(output, head, cases, result, steps):
    from aggregate_campaign import aggregate

    receipts = sorted(output.glob("receipts/*.json"))
    complete = []
    for path in receipts:
        row = read(path)
        if row["success"]:
            row.update(replay=asyncio.run(verify_rollout(output, row)))
            write(path, row)
            complete.append(row)
    if complete:
        metrics = aggregate(complete, output / "metrics", output / "eval-config.yaml")
        write(output / "acceptance.json", {"model": head, "evidence": complete, "metrics": metrics,
              "assigned": len(cases), "steps": steps,
              "complete": not result and len(complete) == len(cases)})
    return result or int(len(complete) != len(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", choices=HEADS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=Path, required=True, help="List of {clip_id, seed} objects")
    parser.add_argument("--steps", type=int, choices=range(30, 199), metavar="30..198")
    parser.add_argument("--port-base", type=int, default=19580)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    cases = read(args.cases)
    keys = {(row["clip_id"], row["seed"]) for row in cases}
    if not cases or len(keys) != len(cases) or {seed for _, seed in keys} - set(SEEDS):
        parser.error("Invalid rollout identity")
    output = args.output.resolve()
    sys.path[:0] = [str(ALPAMAYO / "config/nurec-ppu"), str(BASELINE / "code")]
    import native_services
    from run_batch import simulate_cases
    native_services.ensure_cpu_libraries()
    native_services.PROJECT = INTEGRATION
    if args.verify_existing:
        steps = yaml.safe_load((output / "user-config.yaml").read_text())["simulation_config"]["n_sim_steps"]
        return finish(output, args.head, cases, 0, steps)
    output.mkdir(parents=True, exist_ok=False)
    user, network, command = configs(args.head, output, cases, args.steps, args.port_base)
    with native_services.service_stack(output, user, network, command, hoods=output / "hoods",
                                       cache=output / "cache", startup_timeout=420) as services:
        result = asyncio.run(simulate_cases({"model": f"qwen-{args.head}", "navigation": "recorded"},
                                           cases, user, output, services, args.timeout))
    return finish(output, args.head, cases, result, user["simulation_config"]["n_sim_steps"])


if __name__ == "__main__":
    raise SystemExit(main())
