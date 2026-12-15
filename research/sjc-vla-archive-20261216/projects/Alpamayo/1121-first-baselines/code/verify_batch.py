"""Check actual rollout coverage, seeds, and real camera/trajectory data."""

import argparse
import asyncio
import hashlib
import io
import json
import math
from contextlib import aclosing
from pathlib import Path

from PIL import Image
from alpasim_utils.logs import async_read_pb_log

from aggregate_campaign import aggregate, read_receipts
from campaign import TASK, use_common_torch, write_json


async def inspect_asl(path):
    evidence = {}
    async with aclosing(async_read_pb_log(str(path), raise_on_malformed=True)) as entries:
        async for entry in entries:
            event = entry.WhichOneof("log_entry")
            if event == "driver_session_request":
                evidence["seed"] = entry.driver_session_request.random_seed
            elif event == "driver_camera_image" and "frame" not in evidence:
                frame = entry.driver_camera_image.camera_image
                with Image.open(io.BytesIO(frame.image_bytes)) as image:
                    image.load()
                    evidence["frame"] = {"camera": frame.logical_id, "resolution": list(image.size), "mode": image.mode,
                                         "sha256": hashlib.sha256(frame.image_bytes).hexdigest()}
            elif event == "driver_return" and "plan" not in evidence:
                trajectory = entry.driver_return.trajectory
                poses = trajectory.poses
                if not poses or any(not math.isfinite(pose.pose.vec.x) or not math.isfinite(pose.pose.vec.y) for pose in poses):
                    raise ValueError(f"Driver returned an invalid trajectory in {path}")
                evidence["plan"] = {"waypoints": len(poses), "sha256": hashlib.sha256(trajectory.SerializeToString()).hexdigest()}
            if {"seed", "frame", "plan"} <= evidence.keys():
                return evidence
    raise RuntimeError(f"Missing camera, plan, or seed in {path}")


async def verify(batch, output, require_dlc):
    plan = json.loads((batch / "batch.json").read_text())
    statuses = json.loads((batch / "exit-status.json").read_text())
    allocation = json.loads((batch / "allocation.json").read_text())
    execution_path = batch / "execution.json"
    execution = json.loads(execution_path.read_text()) if execution_path.exists() else {}
    if set(statuses) != set(allocation) or any(statuses.values()):
        raise RuntimeError(f"One or more assigned workers failed: {statuses}")
    if require_dlc and (not execution.get("pool_task") or execution["hostname"] != execution["pool_node"] or len(allocation) != 16):
        raise RuntimeError(f"Real compute-pool acceptance requires 16 workers on the bound DLC node: {execution}")
    model = plan["model"]
    expected = {(model, case["seed"], case["clip_id"]) for case in plan["cases"]}
    results = read_receipts([batch])
    if results.keys() != expected:
        raise RuntimeError(f"Incomplete batch: {len(results)} of {len(expected)} published rollouts")
    items = []
    for key, row in sorted(results.items()):
        evidence = await inspect_asl(Path(row["rollout_directory"]) / "rollout.asl")
        if evidence["seed"] != key[1] or evidence["frame"]["mode"] != "RGB":
            raise RuntimeError(f"ASL seed or RGB validation failed for {key}: {evidence}")
        items.append({**row, "evidence": evidence})
    template = TASK / "config" / ("edge" if model == "edge" else "1.5")
    metrics = aggregate(items, output / "metrics", template / "eval-config.yaml")
    write_json(output / "acceptance.json", {"status": "accepted", "model": model, "execution": execution,
        "rollouts": items, "devices": allocation, "metrics": metrics})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require-dlc", action="store_true")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(TASK / "work") or args.output.exists():
        parser.error("Use a new acceptance directory under the campaign work directory")
    use_common_torch()
    asyncio.run(verify(args.batch, args.output, args.require_dlc))


if __name__ == "__main__":
    main()
