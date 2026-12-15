"""The online spatial VLA, with one explicitly resettable control stream per instance."""
import numpy as np
import torch

from credit_inertia_agentinput import (ModelInput, OVERLAP_STEPS, camera_fields,
                                       prefix_states, states, tracker_state)
from lazy_inertia import select
from standard_driving_agent import FourFrameDrivingAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory


class StreamingDrivingAgent(FourFrameDrivingAgent):
    """Call reset at a new branch, recording, or gap in the half-second control clock."""

    def __init__(self, device="cuda:0", beta=.04, head_rows=16, runtime=None):
        if beta not in (.01, .04):
            raise ValueError("Use a registered streaming operating point (0.01 or 0.04)")
        super().__init__(device=device, beta=0., head_rows=head_rows, runtime=runtime)
        self.beta = float(beta)
        self.previous_action = None

    def reset(self):
        self.previous_action = None

    def get_sensor_config(self):
        config = SensorConfig.build_no_sensors()
        config.cam_f0 = [3]
        return config

    @torch.inference_mode()
    def command(self, agent_input: AgentInput):
        self.initialize()
        local = states(agent_input)
        camera = camera_fields(agent_input.cameras[-1].cam_f0)
        if camera is None:
            raise ValueError("The current calibrated front image is required")
        rgb, calibration = camera
        entry = ModelInput(rgb, calibration, tuple(prefix_states(local)))
        winner, ids, scores = self.emit(entry)
        if self.previous_action is None:
            return winner
        previous_track = None

        def compatibility(slots):
            nonlocal previous_track
            if previous_track is None:
                prior = self.tracker.vocabulary[self.previous_action:self.previous_action+1]
                previous_track = self.tracker.run(tracker_state(local[-2], prior=True), prior)
            current = self.tracker.run(tracker_state(local[-1]), self.tracker.vocabulary[ids[slots]])
            return self.tracker.comfort_matrix(previous_track, current, OVERLAP_STEPS)[0]

        selected, _ = select(scores, self.beta, compatibility, group=4)
        return int(ids[selected])

    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        action = self.command(agent_input)
        trajectory = Trajectory(self.tracker.vocabulary[action].astype(np.float32), self._trajectory_sampling)
        self.previous_action = action
        return trajectory
