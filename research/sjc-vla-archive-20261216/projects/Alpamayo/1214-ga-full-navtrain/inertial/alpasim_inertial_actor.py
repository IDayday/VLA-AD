"""Use each AlpaSim session's own last emitted plan for inertial selection."""

from collections import OrderedDict
import logging

import numpy as np
import torch

from closed_policy import InertialPolicy
from alpasim_actor import (AlpasimActor, ModelInputValidationError, ModelPrediction,
                          configure_deterministic_runtime, densify, driver_main, plan_in_local_frame)


class AlpasimInertialActor(AlpasimActor):
    def __init__(self, cfg, device):
        if cfg.num_trajectory_samples != 1 or cfg.trajectory_selection.strategy != "ALWAYS_FIRST":
            raise ValueError("The inertial selector emits exactly one plan")
        if not cfg.force_determinism:
            raise ValueError("A seeded simulator driver is required")
        configure_deterministic_runtime()
        self.policy = InertialPolicy(cfg.checkpoint_path, device)
        self.emitted = OrderedDict()
        self.logged_inertial_step = False

    @torch.inference_mode()
    def predict(self, prediction):
        if not prediction.ego_pose_history:
            raise ModelInputValidationError("Missing ego history")
        t0 = int(prediction.ego_pose_history[-1].timestamp_us)
        prepared = self._prepare_sample(prediction, t0)
        sample, origin = prepared["sample"], prepared["origin"]
        rotation = sample["ego_history_rot"].reshape(20, 3, 3)[-2]
        yaw_rate = -float(torch.atan2(rotation[1, 0], rotation[0, 0])) / 0.1
        speed = float(prediction.speed)
        pose = (*map(float, origin.vec3[:2]), float(origin.yaw()))
        previous = None
        if prediction.previous_plan is not None:
            issued, previous = self.emitted.pop(id(prediction.previous_plan))
            assert issued is prediction.previous_plan
        item = self.policy.item(sample, str(t0), t0)
        track, state = self.policy.plan_for_session(item, (speed, 0.),
                                                    (float(prediction.acceleration), speed * yaw_rate),
                                                    prediction.command, prediction.inference_seed, pose, t0, previous)
        waypoints = densify(track)
        result = ModelPrediction.from_planar(waypoints[:, :2], waypoints[:, 2])
        ticks = t0 + np.arange(1, 41, dtype=np.uint64) * 100_000
        result.model_t0_us = t0
        result.pose_local_to_rig_t0 = origin
        result.waypoint_timestamps_us = ticks
        result.selected_plan = plan_in_local_frame(result.selected_positions, result.selected_rotations, ticks, origin)
        self.emitted[id(result.selected_plan)] = (result.selected_plan, state)
        # Keep the last plans of active sessions plus a bounded number of finished sessions.
        if len(self.emitted) > 128:
            self.emitted.popitem(last=False)
        if previous is not None and 50_000 < t0 - previous[0] <= 550_000 and not self.logged_inertial_step:
            logging.getLogger(__name__).info("Inertial selection used this session's previous emitted plan")
            self.logged_inertial_step = True
        return result


if __name__ == "__main__":
    lookup = driver_main.model_registry.get
    driver_main.model_registry.get = lambda name: AlpasimInertialActor if name == "alpamayo2_edge" else lookup(name)
    driver_main.main()
