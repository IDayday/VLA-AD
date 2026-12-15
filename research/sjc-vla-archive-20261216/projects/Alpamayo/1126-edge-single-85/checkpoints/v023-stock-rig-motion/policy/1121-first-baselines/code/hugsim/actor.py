"""Alpamayo inference in a process isolated from HUGSIM's random stream."""

import argparse
from bisect import bisect_right
from collections import deque
from dataclasses import replace
import logging
import math
from multiprocessing.connection import Connection
from time import perf_counter
import traceback

import numpy as np
from omegaconf import OmegaConf
import torch
from transformers import LogitsProcessor

from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel
from alpasim_driver.models.base import CameraFrame, DriveCommand, PredictionInput
from alpasim_driver.schema import DriverConfig
from alpasim_grpc.v0.common_pb2 import PoseAtTime
from alpasim_grpc.v0.egodriver_pb2 import NavigationInstruction

from common import CAMERAS, CAMERAS_BY_MODEL, CANDIDATE_COUNT, MODELS, PROJECT, SEEDS, TASK, WEIGHT_MODEL


CLOCK_BASE_US = 3_000_000
EDGE_COT_LIMIT = 512
COMMANDS = {
    0: (DriveCommand.RIGHT, "Turn right"),
    1: (DriveCommand.LEFT, "Turn left"),
    2: (DriveCommand.STRAIGHT, "Continue straight"),
}


def frame_at(frames, target):
    # Before the first actual frame, repeat the initial observation.
    times = [frame.timestamp_us for frame in frames]
    return frames[max(0, bisect_right(times, target) - 1)]


class FinishEdgeReasoning(LogitsProcessor):
    """Give only unfinished candidates their action marker after the native budget."""

    def __init__(self, prompt_length, marker):
        self.prompt_length = prompt_length
        self.marker = marker
        self.rows = None

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.prompt_length + EDGE_COT_LIMIT:
            self.rows = ~(input_ids[:, self.prompt_length:] == self.marker).any(dim=1)
            scores = scores.masked_fill(self.rows[:, None], -torch.inf)
            scores[:, self.marker] = scores[:, self.marker].masked_fill(self.rows, 0)
        return scores


class EdgeAt4Hz(Alpamayo2EdgeModel):
    def __init__(self, model_cfg, device):
        super().__init__(model_cfg, device)
        original = self._model._generate_with_shared_prefill

        def generate(tokenized_data, generation_config, n_samples_total, **kwargs):
            if generation_config.max_new_tokens != EDGE_COT_LIMIT:
                raise ValueError("Unexpected native Edge reasoning budget")
            finish = FinishEdgeReasoning(tokenized_data["input_ids"].shape[1],
                                         self._model.config.traj_ids["future_start"])
            generation_config.max_new_tokens = EDGE_COT_LIMIT + 2
            kwargs["logits_processor"].append(finish)
            result = original(tokenized_data, generation_config, n_samples_total, **kwargs)
            if finish.rows is not None:
                self.forced_candidates = finish.rows.nonzero(as_tuple=True)[0].tolist()
            return result

        self._model._generate_with_shared_prefill = generate
        self.forced_candidates = []

    def predict(self, prediction_input):
        self.forced_candidates = []
        return super().predict(prediction_input)

    def _prepare_sample(self, prediction, t0_us):
        # Let the installed adapter assemble its native set of target slots.
        # Label the images with their actual causal capture times in its prompt.
        slots, capture_times = {}, []
        for camera in self.CAMERA_IDS:
            offsets = (self.FRONT_OFFSETS_US if "camera_front_" in camera else self.OTHER_OFFSETS_US)
            frames = prediction.camera_images[camera]
            slots[camera] = []
            for offset in offsets:
                target = t0_us + offset
                source = frame_at(frames, target)
                slots[camera].append(CameraFrame(target, source.image))
                capture_times.append(source.timestamp_us)
        prepared = super()._prepare_sample(replace(prediction, camera_images=slots), t0_us)
        prepared["sample"]["absolute_timestamps"] = torch.tensor(capture_times, dtype=torch.int64)
        return prepared


def pose_at(timestamp, x, y, z, yaw):
    result = PoseAtTime(timestamp_us=timestamp)
    result.pose.vec.x = x
    result.pose.vec.y = y
    result.pose.vec.z = z
    result.pose.quat.z = math.sin(yaw / 2)
    result.pose.quat.w = math.cos(yaw / 2)
    return result


class History:
    def __init__(self, cameras):
        self.cameras = cameras
        self.frames = {camera: deque(maxlen=10) for camera in cameras}
        self.poses = deque(maxlen=10)
        self.padded_pose = None

    def append(self, rgb, info):
        timestamp = CLOCK_BASE_US + round(float(info["timestamp"]) * 1_000_000)
        x, y, z, _, _, _, yaw = map(float, info["ego_box"])
        if self.poses and timestamp - self.poses[-1].timestamp_us != 250_000:
            raise ValueError("HUGSIM observations need the frozen 0.25-second clock")
        if not self.poses:
            displacement = 2 * float(info["ego_velo"])
            self.padded_pose = pose_at(timestamp - 2_000_000, x - displacement * math.cos(yaw),
                                       y - displacement * math.sin(yaw), z, yaw)
        self.poses.append(pose_at(timestamp, x, y, z, yaw))
        for camera in self.cameras:
            arr = rgb[CAMERAS[camera]]
            if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3:
                raise ValueError(f"Invalid RGB input for {camera}")
            self.frames[camera].append(CameraFrame(timestamp, arr))
        return timestamp

    def input(self, model, timestamp, info, inference_seed, previous):
        command, text = COMMANDS[int(info["command"])]
        poses = list(self.poses)
        if poses[0].timestamp_us > timestamp - 2_000_000:
            poses.insert(0, self.padded_pose)
        images = {name: list(frames) for name, frames in self.frames.items()}
        if model == "1.5":
            images = {name: [frame_at(frames, timestamp - age) for age in (300_000, 200_000, 100_000, 0)]
                      for name, frames in images.items()}
        return PredictionInput(camera_images=images, command=command, speed=float(info["ego_velo"]),
                               acceleration=float(info["accelerate"]), ego_pose_history=poses,
                               inference_seed=inference_seed, previous_plan=previous, route=None,
                               navigation=NavigationInstruction(timestamp_us=timestamp, instruction_text=text))


def load_model(name):
    if name == "1.5":
        from alpasim_driver.models.alpamayo1_5_model import Alpamayo15Model

        model_type, checkpoint = Alpamayo15Model, "Alpamayo-1.5-10B"
    else:
        model_type, checkpoint = EdgeAt4Hz, "Alpamayo2-Edge"
    cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig),
                          OmegaConf.load(TASK / "config" / WEIGHT_MODEL[name] / "driver-config.yaml"))
    cfg.model.checkpoint_path = str(PROJECT / "public/models" / checkpoint)
    cfg.model.force_determinism = True
    if name == "edge-single":
        cfg.model.num_trajectory_samples = 1
        cfg.model.trajectory_selection.strategy = "ALWAYS_FIRST"
    cameras = CAMERAS_BY_MODEL[name]
    if tuple(cfg.inference.use_cameras) != cameras:
        raise ValueError("The HUGSIM camera mapping must match the frozen driver's input order")
    return model_type.from_config(cfg.model, torch.device("cuda"), list(cameras),
                                  cfg.inference.context_length, 10)


def controller_plan(prediction):
    times = (prediction.waypoint_timestamps_us.astype(np.int64) - prediction.model_t0_us) / 1e6
    targets = np.arange(1, 9) * 0.5
    if times[0] > targets[0] or times[-1] < targets[-1] or not np.all(np.diff(times) > 0):
        raise ValueError("Model trajectory does not cover HUGSIM's eight controller timestamps")
    xy = prediction.selected_positions[:, :2]
    if not np.isfinite(xy).all():
        raise ValueError("Model returned nonfinite positions")
    # Native xyz is (forward, left, up). HUGSIM control is (right, forward).
    return np.column_stack((-np.interp(targets, times, xy[:, 1]), np.interp(targets, times, xy[:, 0])))


def serve(connection, name):
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise ValueError("A HUGSIM actor needs one assigned PPU")
    properties = torch.cuda.get_device_properties(0)
    model = load_model(name)
    connection.send({"status": "READY", "uuid": str(properties.uuid), "device": properties.name})
    history = None
    while True:
        request = connection.recv()
        kind = request[0]
        if kind == "QUIT":
            return
        if kind == "BEGIN":
            _, session_seed = request
            if session_seed not in SEEDS:
                raise ValueError("The actor requires one of the three fixed AlpaSim seeds")
            history = History(model.camera_ids)
            previous = None
            index = 0
            connection.send({"status": "BEGIN", "session_seed": session_seed})
            continue
        if kind != "STEP" or history is None:
            raise ValueError(f"Unexpected actor request {kind}")
        _, rgb, info = request
        started = perf_counter()
        timestamp = history.append(rgb, info)
        model_input = history.input(name, timestamp, info, session_seed + index, previous)
        prediction = model.predict(model_input)
        count = len(prediction.candidate_positions)
        if count != CANDIDATE_COUNT[name] or not 0 <= prediction.selected_index < count:
            raise ValueError(f"Unexpected candidate count or selection for {name}")
        previous = prediction.selected_plan
        connection.send({"status": "STEP", "plan": controller_plan(prediction),
                         "choice": int(prediction.selected_index), "candidate_count": count,
                         "inference_seed": session_seed + index,
                         "forced_candidates": getattr(model, "forced_candidates", []),
                         "milliseconds": 1000 * (perf_counter() - started)})
        index += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("fd", type=int)
    args = parser.parse_args()
    with Connection(args.fd) as connection:
        try:
            serve(connection, args.model)
        except EOFError:
            pass
        except Exception:
            connection.send({"status": "FAILED", "error": traceback.format_exc()})
            raise
