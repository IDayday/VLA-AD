"""Replay only the first observed-frame packets from an existing eval875 ASL on CPU."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
import hashlib
import json
from pathlib import Path

import grpc
import torch
from alpasim_utils.logs import async_read_pb_log
from alpasim_grpc.v0.egodriver_pb2_grpc import EgodriverServiceStub, add_EgodriverServiceServicer_to_server

from alpasim_adapter import driver_config, make_service
from alpasim_audit import MATCHED_FIRST
from alpasim_contract import BASE, CAMERA, SEED, TEMPLATE, population, read, task_path, write
from alpasim_rpc_smoke import DirectFixtureFrontend, ReferenceStub


async def first_packets(asl):
    session, camera, route, shots = None, None, None, []
    async with aclosing(async_read_pb_log(str(asl), raise_on_malformed=True)) as source:
        async for row in source:
            kind = row.WhichOneof("log_entry")
            if kind == "driver_session_request":
                session = row.driver_session_request
            elif kind == "driver_camera_image" and row.driver_camera_image.camera_image.logical_id == CAMERA:
                camera = row.driver_camera_image
            elif kind == "route_request":
                route = row.route_request
            elif kind == "driver_ego_trajectory":
                shots.append(row.driver_ego_trajectory)
            elif kind == "driver_request":
                return session, camera, route, shots, row.driver_request
    raise ValueError(f"Could not find the initial driver inputs in {asl}")


def loopback(root, arm, backend, supplied):
    session, camera, route, shots, request = supplied
    service = make_service(driver_config(TEMPLATE / "driver-config.yaml", arm, 0, smoke=True),
                           arm=arm, backend=backend, trace=root / arm)
    with ThreadPoolExecutor(max_workers=4) as threads:
        server = grpc.server(threads)
        add_EgodriverServiceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            with grpc.insecure_channel(f"127.0.0.1:{port}", options=(("grpc.enable_http_proxy", 0),)) as channel:
                grpc.channel_ready_future(channel).result(timeout=10)
                stub = EgodriverServiceStub(channel)
                stub.start_session(session, timeout=10)
                for observation in shots:
                    stub.submit_egomotion_observation(observation, timeout=10)
                stub.submit_route(route, timeout=10)
                stub.submit_image_observation(camera, timeout=10)
                result = stub.drive(request, timeout=10)
        finally:
            server.stop(grace=0).wait()
            service.stop_worker()
    trace = read_jsonl(root / arm / f"{request.session_uuid}.jsonl")
    if len(trace) != 1 or len(result.debug_info.sampled_trajectories) != 1 or len(result.trajectory.poses) != 9:
        raise ValueError("Archived ingress did not return one full target trajectory")
    return trace[0]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise ValueError("Run this probe with CUDA_VISIBLE_DEVICES empty")
    torch.set_num_threads(1)
    receipt = args.receipt.resolve(strict=True)
    row = read(receipt)
    if (not receipt.is_relative_to(BASE / "work/formal") or row["clip_id"] not in population() or
        (row["seed"], row["model"], row["navigation"], row["success"]) != (SEED, "recog-il", "recorded", True)):
        raise ValueError("Choose one existing original public IL main-seed eval875 receipt")
    asl = Path(row["rollout_directory"]) / "rollout.asl"
    supplied = asyncio.run(first_packets(asl))
    session, camera, route, shots, request = supplied
    if session is None or camera is None or route is None or not shots or session.random_seed != SEED:
        raise ValueError("The archived first decision lacks a required observation")
    poses = [pose.timestamp_us for packet in shots for pose in packet.trajectory.poses]
    anchor = camera.camera_image.frame_end_us
    if anchor != request.time_now_us or max(poses) != anchor or min(poses) > anchor - 1_500_000:
        raise ValueError("The archived camera and ego-history grids disagree")
    output = task_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    native = loopback(output, "native", ReferenceStub(), supplied)
    direct = loopback(output, "direct", DirectFixtureFrontend(output), supplied)
    if any(native[field] != direct[field] for field in MATCHED_FIRST):
        raise ValueError("The two model boundaries did not receive the same real observations")
    write(output / "acceptance.json", {"status": "archived_real_ingress_fixture_pass", "source_receipt": str(receipt),
        "source_asl": str(asl), "clip_id": row["clip_id"], "seed": SEED,
        "first_request_us": request.time_now_us, "camera_payload_sha256": hashlib.sha256(camera.camera_image.image_bytes).hexdigest(),
        "history_pose_range_us": [min(poses), max(poses)], "ego_observation_packets": len(shots),
        "ego_poses": len(poses), "ego_dynamic_states": sum(len(packet.dynamic_states) for packet in shots),
        "direct_actor_forward": "synthetic weights and features", "native_il_forward": "fixture backend",
        "replayed_original_actions_or_scores": False, "trace": {"native": native, "direct": direct}})


if __name__ == "__main__":
    main()
