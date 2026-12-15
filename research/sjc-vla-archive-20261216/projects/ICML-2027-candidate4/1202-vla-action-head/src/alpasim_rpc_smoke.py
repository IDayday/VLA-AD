"""CPU-only gRPC contract test with real direct-head code and deterministic fixture states."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

from alpasim_adapter import driver_config, make_service, observed, output_trajectory
from alpasim_contract import CAMERA, SEED, TEMPLATE, task_path, write

import grpc
import numpy as np
from PIL import Image
import torch
from alpasim_grpc.v0 import common_pb2 as message
from alpasim_grpc.v0 import egodriver_pb2 as drive
from alpasim_grpc.v0.egodriver_pb2_grpc import EgodriverServiceStub, add_EgodriverServiceServicer_to_server


YAW = 0.37
T0 = 3_500_000


class ReferenceStub:
    def __init__(self):
        self.outputs = []

    def predict(self, safe):
        if safe.previous_plan is not None or safe.route is not None or safe.navigation is not None:
            raise ValueError("Restricted fields reached the native policy boundary")
        anchor, _, _, _, _, reference, _ = observed(safe)
        if any(p.timestamp_us > anchor for p in safe.ego_pose_history):
            raise ValueError("Future history leaked")
        time = np.arange(1, 9) * .5
        poses = np.stack((time * 3, time * .35, np.full(8, 0.1)), axis=1)
        self.outputs.append(poses)
        return output_trajectory(poses, anchor, reference)


class DirectFixtureFrontend:
    def __init__(self, scratch):
        from direct_actor import DirectActor
        from policy import DrivingPolicy

        torch.manual_seed(0)
        spec = dict(width=32, depth=1, ego_only=False)
        model = DirectActor(**spec)
        checkpoint = scratch / "fixture-checkpoint.pt"
        torch.save(dict(architecture="direct_actor", spec=spec, state_dict=model.state_dict()), checkpoint)
        self.head = DrivingPolicy(checkpoint, "cpu")
        self.outputs = []

    def predict(self, case, aux, inference_seed):
        from features_online import prompt_and_aux

        _, checked = prompt_and_aux(case)
        np.testing.assert_allclose(checked, aux, rtol=0, atol=2e-6)
        z = np.broadcast_to(np.linspace(-0.25, 0.25, 384, dtype=np.float32), (64, 384)).copy()
        plan = self.head.from_features(z, np.ones(64, dtype=bool), checked)
        self.outputs.append(plan)
        return plan


def pose_at(timestamp):
    shift = (timestamp - T0) * 3 * 1e-6
    return message.PoseAtTime(timestamp_us=timestamp,
        pose=message.Pose(vec=message.Vec3(x=10 + shift * np.cos(YAW), y=-2 + shift * np.sin(YAW)),
                          quat=message.Quat(w=np.cos(YAW / 2), z=np.sin(YAW / 2))))


def run_arm(root, arm, backend):
    cfg = driver_config(TEMPLATE / "driver-config.yaml", arm, 0, smoke=True)
    service = make_service(cfg, arm=arm, backend=backend, trace=root / arm)
    session = str(uuid4())
    responses = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        server = grpc.server(workers)
        add_EgodriverServiceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            with grpc.insecure_channel(f"127.0.0.1:{port}", options=(("grpc.enable_http_proxy", 0),)) as channel:
                grpc.channel_ready_future(channel).result(timeout=10)
                stub = EgodriverServiceStub(channel)
                request = drive.DriveSessionRequest(session_uuid=session, random_seed=SEED)
                camera = request.rollout_spec.vehicle.available_cameras.add(logical_id=CAMERA)
                camera.intrinsics.resolution_h, camera.intrinsics.resolution_w = (64, 96)
                pinhole = camera.intrinsics.opencv_pinhole_param
                pinhole.focal_length_x = pinhole.focal_length_y = 80
                pinhole.principal_point_x, pinhole.principal_point_y = 48, 32
                stub.start_session(request, timeout=10)

                for rpc, packet in ((stub.submit_recording_ground_truth, drive.GroundTruthRequest()),
                                    (stub.submit_vectorized_observation, drive.VectorizedObservation())):
                    try:
                        rpc(packet, timeout=10)
                    except grpc.RpcError as error:
                        if error.code() != grpc.StatusCode.PERMISSION_DENIED:
                            raise
                    else:
                        raise ValueError("A privileged RPC was accepted")

                times = list(range(T0 - 1_700_000, T0 + 200_001, 100_000))
                dynamics = [message.DynamicState(linear_velocity=message.Vec3(x=3 if t <= T0 + 100_000 else 25),
                                                 linear_acceleration=message.Vec3(x=0.4, y=-0.1)) for t in times]
                stub.submit_egomotion_observation(drive.RolloutEgoTrajectory(session_uuid=session,
                    trajectory=message.Trajectory(poses=[pose_at(t) for t in times]), dynamic_states=dynamics), timeout=10)
                stub.submit_route(drive.RouteRequest(session_uuid=session,
                    route=drive.Route(waypoints=[message.Vec3(x=20, y=8)])), timeout=10)
                image = BytesIO()
                array = np.arange(64 * 96 * 3, dtype=np.int64).reshape(64, 96, 3).astype(np.uint8)
                Image.fromarray(array).save(image, format="PNG")
                for anchor in (T0, T0 + 100_000):
                    stub.submit_image_observation(drive.RolloutCameraImage(session_uuid=session,
                        camera_image=drive.RolloutCameraImage.CameraImage(logical_id=CAMERA, frame_start_us=anchor-30_000,
                                                                            frame_end_us=anchor, image_bytes=image.getvalue())), timeout=10)
                    response = stub.drive(drive.DriveRequest(session_uuid=session, time_now_us=anchor,
                                                          time_query_us=anchor + 100_000), timeout=10)
                    poses = list(response.trajectory.poses)
                    if len(response.debug_info.sampled_trajectories) != 1 or [p.timestamp_us for p in poses] != [anchor+i*500_000 for i in range(9)]:
                        raise ValueError("Unexpected gRPC output candidate count or waypoint clock")
                    origin = pose_at(anchor).pose.vec
                    rel = backend.outputs[-1]
                    pred = np.asarray([[p.pose.vec.x, p.pose.vec.y] for p in poses])
                    rotation = np.array([[np.cos(YAW), np.sin(YAW)], [-np.sin(YAW), np.cos(YAW)]])
                    expected = np.vstack((np.zeros((1, 2)), rel[:, :2])) @ rotation + np.array([origin.x, origin.y])
                    np.testing.assert_allclose(pred, expected, rtol=0, atol=2e-5)
                    responses.append({"candidate_count": 1, "timestamps_us": [p.timestamp_us for p in poses],
                                      "max_coordinate_error_m": float(np.abs(pred - expected).max())})
                stub.close_session(drive.DriveSessionCloseRequest(session_uuid=session), timeout=10)
        finally:
            server.stop(grace=0).wait()
            service.stop_worker()
    trace = [json.loads(x) for x in (root / arm / f"{session}.jsonl").read_text().splitlines()]
    if [row["inference_seed"] for row in trace] != [SEED, SEED + 1] or [row["decision"] for row in trace] != [0, 1]:
        raise ValueError("Session seed/counter mismatch")
    return {"trace": trace, "responses": responses, "session": session}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = task_path(args.output)
    if torch.cuda.is_available():
        raise ValueError("Run this smoke with CUDA_VISIBLE_DEVICES empty")
    torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=False)
    a = run_arm(root, "native", ReferenceStub())
    b = run_arm(root, "direct", DirectFixtureFrontend(root))
    keys = ("camera_us", "history_us", "inference_seed", "command", "rgb_sha256", "initial_aux_sha256", "initial_rig_pose_sha256")
    if any(a["trace"][0][key] != b["trace"][0][key] for key in keys):
        raise ValueError("First-observation audit mismatch")
    proof = {"status": "cpu_rpc_fixture_pass", "real_rpc_calls": True, "direct_actor_forward": "synthetic weights and features",
             "native_il_forward": "fixture backend", "privileged_rpcs_rejected": True,
             "first_observation_identity": {key: a["trace"][0][key] for key in keys}, "arms": {"native": a, "direct": b}}
    write(root / "acceptance.json", proof)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
