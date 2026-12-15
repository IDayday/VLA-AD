"""Run the selected eight-waypoint policy through the team AlpaSim driver interface."""

import numpy as np
import torch

from alpasim_driver import main as driver_main
from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel
from alpasim_driver.models.alpamayo_base import configure_deterministic_runtime
from alpasim_driver.models.base import ModelInputValidationError, ModelPrediction
from alpasim_driver.models.trajectory_selection import plan_in_local_frame
from planner import SimulatorPlanner


def densify(track):
    native_times = np.arange(9) * 5
    ticks = np.arange(1, 41)
    points = np.vstack((np.zeros((1, 3)), track))
    points[:, 2] = np.unwrap(points[:, 2])
    return np.stack([np.interp(ticks, native_times, col) for col in points.T], axis=-1)


class AlpasimActor(Alpamayo2EdgeModel):
    def __init__(self, cfg, device):
        if cfg.num_trajectory_samples != 1 or cfg.trajectory_selection.strategy != "ALWAYS_FIRST":
            raise ValueError("Only the trajectory selected by the trained scorer is passed to AlpaSim")
        if not cfg.force_determinism:
            raise ValueError("A seeded simulator driver is required")
        configure_deterministic_runtime()
        self.policy = SimulatorPlanner(cfg.checkpoint_path, device)

    @torch.inference_mode()
    def predict(self, prediction):
        if not prediction.ego_pose_history:
            raise ModelInputValidationError("Missing ego history")
        t0 = int(prediction.ego_pose_history[-1].timestamp_us)
        prepared = self._prepare_sample(prediction, t0)
        sample = prepared["sample"]
        prior_rotation = sample["ego_history_rot"].reshape(20, 3, 3)[-2]
        yaw_rate = -float(torch.atan2(prior_rotation[1, 0], prior_rotation[0, 0])) / 0.1
        item = self.policy.item(sample, str(t0), t0)
        speed = float(prediction.speed)
        track = self.policy.predict(item, (speed, 0.0),
                                    (float(prediction.acceleration), speed * yaw_rate),
                                    prediction.command, prediction.inference_seed)
        waypoints = densify(track)
        result = ModelPrediction.from_planar(waypoints[:, :2], waypoints[:, 2])
        timestamps = t0 + np.arange(1, 41, dtype=np.uint64) * 100_000
        origin = prepared["origin"]
        result.model_t0_us = t0
        result.pose_local_to_rig_t0 = origin
        result.waypoint_timestamps_us = timestamps
        result.selected_plan = plan_in_local_frame(result.selected_positions, result.selected_rotations, timestamps, origin)
        return result


if __name__ == "__main__":
    lookup = driver_main.model_registry.get
    driver_main.model_registry.get = lambda name: AlpasimActor if name == "alpamayo2_edge" else lookup(name)
    driver_main.main()
