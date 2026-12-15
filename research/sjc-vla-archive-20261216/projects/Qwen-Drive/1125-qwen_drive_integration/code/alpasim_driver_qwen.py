"""Qwen-Drive trajectory plugin for the existing AlpaSim Driver gRPC server."""

import argparse
import logging
from pathlib import Path

import numpy as np

from alpasim_driver.models.alpamayo_base import _trajectory_from_pose_messages
from alpasim_driver.models.base import BaseTrajectoryModel, ModelInputValidationError, ModelPrediction
from policy import (
    CAMERAS, CAMERA_VIEWS, FRAME_OFFSETS_US, FUTURE_OFFSETS_US, HEADS, HISTORY_OFFSETS_US,
    Policy, body_dynamics, causal_frames, driving_scene, local_history,
)


class QwenAlpaSim(BaseTrajectoryModel):
    def __init__(self, policy):
        self.policy = policy

    @classmethod
    def from_config(cls, model_cfg, device, camera_ids, context_length, output_frequency_hz):
        if tuple(camera_ids) != CAMERAS or context_length != 4 or output_frequency_hz != 10:
            raise ValueError("Qwen-Drive expects three ordered cameras, four frames and 10 Hz waypoints")
        path = Path(model_cfg.checkpoint_path)
        head = {directory: head for head, directory in HEADS.items()}[path.name]
        return cls(Policy(head, weights=path.parent, device=device))

    @property
    def camera_ids(self):
        return list(CAMERAS)

    @property
    def context_length(self):
        return 4

    @property
    def output_frequency_hz(self):
        return 10

    def _encode_command(self, command):
        return command.name.lower()

    def _navigation_command(self, observation):
        return self._encode_command(observation.command)

    def _scene(self, observation, command):
        self._validate_cameras(observation.camera_images)
        at = min(frames[-1][0] for frames in observation.camera_images.values())
        try:
            cameras = {
                view: causal_frames(observation.camera_images[camera], at + FRAME_OFFSETS_US, 25_000)
                for view, camera in zip(CAMERA_VIEWS, CAMERAS, strict=True)
            }
            unique_poses = {pose.timestamp_us: pose for pose in observation.ego_pose_history}
            source = _trajectory_from_pose_messages(list(unique_poses.values()))
            grid = at + HISTORY_OFFSETS_US
            if grid[0] < source.timestamps_us[0] or grid[-1] > source.timestamps_us[-1]:
                raise ValueError(f"Rig poses do not cover the camera history ending at {at}")
            history = source.interpolate(grid.astype(np.uint64))
            rotation = history.rotation_matrices()
            yaw = np.unwrap(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
            xy = history.positions[:, :2].astype(np.float64)
            velocity, acceleration = body_dynamics(xy, yaw)
            scene = driving_scene(cameras, local_history(xy, yaw), velocity, acceleration,
                                  command, token=str(at))
        except ValueError as error:
            raise ModelInputValidationError(str(error)) from error
        return scene, history.last_pose, at

    def _prediction(self, plan, reasoning, at, reference_pose):
        prediction = ModelPrediction.from_planar(plan[:, :2], plan[:, 2])
        prediction.model_t0_us = at
        prediction.pose_local_to_rig_t0 = reference_pose
        prediction.waypoint_timestamps_us = (at + FUTURE_OFFSETS_US).astype(np.uint64)
        prediction.reasoning_text = reasoning
        return prediction

    def predict(self, observation):
        scene, pose, at = self._scene(observation, self._navigation_command(observation))
        plan, reasoning = self.policy.plan(scene, observation.inference_seed)
        return self._prediction(plan, reasoning, at, pose)


def main():
    from alpasim_driver.main import serve
    from alpasim_driver.schema import DriverConfig
    from alpasim_plugins.plugins import models
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("port", help="port=PORT as supplied by the native service launcher")
    args = parser.parse_args()
    port = int(args.port.removeprefix("port="))
    cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig), OmegaConf.load(args.config), {"port": port})
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    models.get_available()["qwen_drive"] = QwenAlpaSim
    serve(cfg)


if __name__ == "__main__":
    main()
