"""Pair the original ReCogDrive IL and a direct action head on the pinned gRPC service."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
from importlib import import_module
import json
import logging
import os
from pathlib import Path
import signal
import sys
from time import perf_counter
from unittest.mock import patch

from alpasim_contract import CAMERA, DRIVER, IL_CHECKPOINT, INTERVAL_US, TASK, VLM, task_path

sys.path[:0] = [str(DRIVER), str(DRIVER / "vendor")]

import grpc
import numpy as np
import torch
from omegaconf import OmegaConf
from alpasim_grpc.v0.egodriver_pb2_grpc import add_EgodriverServiceServicer_to_server
from alpasim_driver import main as vendor
from alpasim_driver.models.alpamayo_base import _trajectory_from_pose_messages
from alpasim_driver.models.base import BaseTrajectoryModel, ModelInputValidationError, ModelPrediction
from alpasim_driver.schema import DriverConfig


def configure_scratch(cache):
    cache = task_path(cache)
    for name in ("HF_HOME", "HF_MODULES_CACHE", "TMPDIR", "XDG_CACHE_HOME", "TORCH_HOME", "TRITON_CACHE_DIR",
                 "TORCHINDUCTOR_CACHE_DIR", "MPLCONFIGDIR"):
        directory = cache / name.lower()
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      PYGAME_HIDE_SUPPORT_PROMPT="1", _CHECK_PEFT="0")
    return cache


def observed(prediction):
    """Return exactly four camera-causal rig poses and the matching physical state."""
    if set(prediction.camera_images) != {CAMERA} or len(prediction.camera_images[CAMERA]) != 1:
        raise ModelInputValidationError("Expected one frame from AlpaSim's front wide camera")
    [(anchor, rgb)] = prediction.camera_images[CAMERA]
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ModelInputValidationError("Expected decoded host RGB as HWC uint8")
    if anchor < 3 * INTERVAL_US:
        raise ModelInputValidationError("Camera time has no causal 1.5 second interval")
    poses = {}
    for item in prediction.ego_pose_history:
        if item.timestamp_us <= anchor:
            old = poses.setdefault(item.timestamp_us, item)
            if old != item:
                raise ModelInputValidationError("Conflicting historical poses at an identical timestamp")
    dynamics = [(time, obs) for time, obs in (prediction.ego_rig_dynamics or []) if time == anchor]
    if anchor not in poses or not dynamics or any(obs != dynamics[0][1] for _, obs in dynamics):
        raise ModelInputValidationError("Rig pose and velocity/acceleration must coincide with camera time")
    times = list(range(anchor - 3 * INTERVAL_US, anchor + 1, INTERVAL_US))
    if min(poses) > times[0]:
        raise ModelInputValidationError("Missing history through 1.5 seconds before camera time")
    trajectory = _trajectory_from_pose_messages(list(poses.values())).interpolate(np.asarray(times, dtype=np.uint64))
    matrices = trajectory.rotation_matrices()
    angles = np.arctan2(matrices[:, 1, 0], matrices[:, 0, 0])
    co, si = np.cos(angles[-1]), np.sin(angles[-1])
    world_to_rig = np.array([[co, -si], [si, co]])
    xy = (trajectory.positions[:, :2] - trajectory.positions[-1, :2]) @ world_to_rig
    delta = (angles - angles[-1] + np.pi) % (2 * np.pi) - np.pi
    history = np.column_stack((xy, delta)).astype(np.float32)
    command = np.eye(4, dtype=np.float32)[int(prediction.command)]
    motion = dynamics[0][1]
    dynamic = np.array([motion.linear_velocity.x, motion.linear_velocity.y,
                       motion.linear_acceleration.x, motion.linear_acceleration.y], dtype=np.float32)
    aux = np.concatenate((history.ravel(), command, dynamic, command))
    if not np.isfinite(aux).all():
        raise ModelInputValidationError("Nonfinite causal state")
    # Retain only model-allowed fields. Discrete command was already derived by the frozen service.
    safe = replace(prediction, ego_pose_history=list(poses.values()), ego_rig_dynamics=dynamics[:1],
                   previous_plan=None, route=None, navigation=None)
    return int(anchor), rgb, history, aux, times, trajectory.last_pose, safe


def feature_case(history, aux, rgb, token):
    raw = []
    for x, y, heading in history:
        raw.append({"ego2global_translation": [float(x), float(y), 0.0],
                    "ego2global_rotation": [float(np.cos(heading / 2)), 0.0, 0.0, float(np.sin(heading / 2))],
                    "ego_dynamic_state": aux[16:20], "driving_command": aux[12:16]})
    return {"token": token, "images": [rgb], "raw_states": raw}


def output_trajectory(poses, anchor, reference):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape != (8, 3) or not np.isfinite(poses).all():
        raise ValueError("Expected one finite [8,3] command in rear-axle meters and radians")
    output = ModelPrediction.from_planar(poses[:, :2], poses[:, 2])
    output.model_t0_us = anchor
    output.pose_local_to_rig_t0 = reference
    output.waypoint_timestamps_us = anchor + INTERVAL_US * np.arange(1, 9, dtype=np.uint64)
    return output


class DirectBackend:
    def __init__(self, checkpoint, width, policy_module, cache):
        policy = import_module(policy_module)
        if Path(policy.__file__).resolve() != (TASK / "src" / f"{policy_module}.py").resolve():
            raise ValueError(f"Unexpected source for frozen policy '{policy_module}': {policy.__file__}")
        # The existing policy is 384-wide. A later compatible exported head must declare its width explicitly.
        declared_width = getattr(policy.DrivingPolicy, "feature_width", 384)
        if declared_width != width:
            raise ValueError(f"{policy_module}.DrivingPolicy declares width {declared_width}; requested {width}")
        self.head = policy.DrivingPolicy(checkpoint, "cuda:0")
        self.width = width
        if width == 384:
            import features_online

            with patch.object(features_online, "runtime_environment", lambda: configure_scratch(cache / "frontend")):
                self.front = features_online.FrozenReCogDrive("cuda:0")
        else:
            import raw_vlm

            raw_cache = task_path(cache / "frontend")
            with patch.object(raw_vlm, "runtime_path", task_path):
                self.front = raw_vlm.RawVLM("cuda:0", runtime=raw_cache)

    @torch.inference_mode()
    def predict(self, case, aux, inference_seed):
        if self.width == 384:
            result = self.front.one(case, tokens=64)
            z = torch.as_tensor(result["z"], device="cuda:0").bfloat16().float()
        else:
            result = self.front.feature_tensors(case)
            z = result["z"]
        actual_aux = torch.as_tensor(result["aux"]).float().cpu().numpy()
        if not np.allclose(actual_aux, aux, rtol=0.0, atol=2e-6) or tuple(z.shape) != (64, self.width) or tuple(result["mask"].shape) != (64,):
            raise ValueError("Online features do not match the frozen ego-conditioning contract")
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(inference_seed)
            torch.cuda.manual_seed_all(inference_seed)
            return self.head.from_features(z, result["mask"], actual_aux)


class PairedModel(BaseTrajectoryModel):
    def __init__(self, arm, backend, trace):
        self.arm = arm
        self.backend = backend
        self.trace = trace

    @classmethod
    def from_config(cls, *_args, **_kwargs):
        raise RuntimeError("Build the explicitly frozen paired model in make_service")

    @property
    def camera_ids(self):
        return [CAMERA]

    @property
    def context_length(self):
        return 1

    @property
    def output_frequency_hz(self):
        return 2

    def _encode_command(self, command):
        return np.eye(4, dtype=np.float32)[int(command)]

    def predict(self, prediction_input):
        began = perf_counter()
        anchor, rgb, history, aux, times, pose, safe = observed(prediction_input)
        if self.arm == "native":
            plan = self.backend.predict(safe)
        else:
            raw = feature_case(history, aux, rgb, f"{self.session}|{anchor}")
            plan = output_trajectory(self.backend.predict(raw, aux, safe.inference_seed), anchor, pose)
        if (plan.candidate_positions.shape != (1, 8, 3) or plan.selected_index != 0 or plan.model_t0_us != anchor
                or list(plan.waypoint_timestamps_us) != [anchor + i * INTERVAL_US for i in range(1, 9)]
                or not np.isfinite(plan.candidate_positions).all() or not np.isfinite(plan.candidate_rotations).all()):
            raise ValueError("Backend changed the one-plan 2 Hz rig-frame contract")
        row = {"arm": self.arm, "decision": self.step, "inference_seed": int(safe.inference_seed), "camera_us": anchor,
               "history_us": times, "command": int(safe.command), "waypoints_us": list(map(int, plan.waypoint_timestamps_us)),
               "elapsed_s": perf_counter() - began}
        if self.step == 0:
            canonical = next(p.pose.SerializeToString(deterministic=True) for p in safe.ego_pose_history if p.timestamp_us == anchor)
            row.update(rgb_sha256=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(), rgb_shape=list(rgb.shape),
                       initial_aux_sha256=hashlib.sha256(aux.astype("<f4").tobytes()).hexdigest(),
                       initial_rig_pose_sha256=hashlib.sha256(canonical).hexdigest())
        with (self.trace / f"{self.session}.jsonl").open("a") as sink:
            sink.write(json.dumps(row, allow_nan=False) + "\n")
        return plan


class PairedService(vendor.EgoDriverService):
    def _run_batch(self, batch):
        if len(batch) != 1:
            raise ValueError("The frozen service accepts one active rollout per PPU")
        job = batch[0]
        self._model.session = job.session_id
        self._model.step = job.session.inference_count
        return super()._run_batch(batch)

    def submit_recording_ground_truth(self, request, context):
        context.abort(grpc.StatusCode.PERMISSION_DENIED, "Ground truth is not a driving input")

    def submit_vectorized_observation(self, request, context):
        context.abort(grpc.StatusCode.PERMISSION_DENIED, "Vectorized observations are not driving inputs")


def driver_config(config, arm, port, *, smoke=False):
    cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig), OmegaConf.load(config))
    cfg.host = "127.0.0.1"
    cfg.port = port
    cfg.model.model_type = "recogdrive" if arm == "native" else "c4-direct"
    cfg.model.checkpoint_path = str(IL_CHECKPOINT)
    cfg.model.tokenizer_path = str(VLM)
    cfg.model.device = "cpu" if smoke else "cuda"
    cfg.model.image_decode_device = "cpu"
    cfg.model.num_trajectory_samples = 1
    cfg.inference.use_cameras = [CAMERA]
    cfg.inference.output_frequency_hz = 2
    cfg.inference.context_length = 1
    cfg.inference.max_batch_size = 1
    cfg.route.use_waypoint_commands = True
    cfg.trajectory_optimizer.enabled = False
    cfg.plot_debug_images = False
    return cfg


def make_service(cfg, *, arm, backend, trace):
    trace.mkdir(parents=True, exist_ok=False)
    model = PairedModel(arm, backend, trace)
    with patch.object(vendor, "_create_model", return_value=model):
        return PairedService(cfg)


def serve(args):
    if torch.cuda.device_count() != 1:
        raise ValueError("AlpaSim driver requires exactly one assigned PPU")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    trace = task_path(args.trace)
    cache = configure_scratch(trace.parent / "driver-scratch")
    cfg = driver_config(args.config, args.arm, args.port)
    if args.arm == "native":
        from recog_model import ReCogDriveModel

        backend = ReCogDriveModel.from_config(cfg.model, torch.device("cuda"), [CAMERA], 1, 2)
    else:
        cfg.model.checkpoint_path = str(args.checkpoint.resolve(strict=True))
        backend = DirectBackend(args.checkpoint, args.feature_width, args.policy_module, cache)
    cfg.output_dir = str(trace.parent / "driver")
    Path(cfg.output_dir).mkdir(exist_ok=True)
    OmegaConf.save(cfg, str(Path(cfg.output_dir) / "resolved.yaml"), resolve=True)
    service = make_service(cfg, arm=args.arm, backend=backend, trace=trace)
    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    add_EgodriverServiceServicer_to_server(service, server)
    if server.add_insecure_port(f"127.0.0.1:{args.port}") != args.port:
        service.stop_worker()
        raise ValueError(f"Cannot bind requested loopback port {args.port}")
    def stop(_signum, _frame):
        server.stop(grace=0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    server.start()
    try:
        server.wait_for_termination()
    finally:
        server.stop(grace=0).wait()
        service.stop_worker()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--arm", choices=("native", "direct"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--feature-width", type=int, choices=(384, 1536), default=384)
    parser.add_argument("--policy-module", default="policy")
    args = parser.parse_args()
    if (args.arm == "direct") != (args.checkpoint is not None):
        parser.error("A frozen direct checkpoint is required only for the direct arm")
    logging.basicConfig(level=logging.INFO)
    serve(args)
