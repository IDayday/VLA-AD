"""Apply the same extended-comfort rule to a live simulator's actual prior plan."""

from pathlib import Path
import math
import sys

import numpy as np
import torch

from geometry import INTERVAL, choose, comfort, rollout

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT.parent / "1121-first-baselines/code/navsim_r2")]
from planner import SimulatorPlanner, to_device
from model import ranking
from score import runtime


class InertialPolicy(SimulatorPlanner):
    def __init__(self, checkpoint, device="cuda:0"):
        super().__init__(checkpoint, device)
        runtime(2)
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

        assert self.group in ("g5", "g2v2")
        self.vehicle = get_pacifica_parameters()
        self.simulator = PDMSimulator(TrajectorySampling(num_poses=40, interval_length=INTERVAL))
        self.reset()

    def reset(self):
        self.previous = None

    def plan(self, item, velocity, acceleration, command, seed, pose, time_us):
        track, self.previous = self.plan_for_session(item, velocity, acceleration, command, seed, pose,
                                                     time_us, self.previous)
        return track

    @torch.inference_mode()
    def plan_for_session(self, item, velocity, acceleration, command, seed, pose, time_us, previous):
        from nuplan.common.actor_state.ego_state import EgoState
        from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint

        native = self.collator([item])
        command_values = np.eye(4, dtype=np.float32)[int(command)]
        ego = torch.tensor([[0., 0., 0., *velocity, *acceleration, *command_values]], dtype=torch.float32)
        assert ego.shape == (1, 11) and torch.isfinite(ego).all()
        batch = to_device(dict(tokenized=native["tokenized_data"], history=native["traj_data"], ego=ego,
                               cameras=torch.empty(0, dtype=torch.long), times=torch.empty(0, dtype=torch.long),
                               target=None), self.device)
        torch.manual_seed(int(seed))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            proposals, scores = self.model(batch)
        base = ranking(scores[self.group][0], True).cpu().numpy()
        tracks = proposals[0].float().cpu().numpy()
        if tracks.shape != (64, 8, 3) or not np.isfinite(tracks).all() or not np.isfinite(base).all():
            raise ValueError("Invalid closed-loop candidate pool")
        dt = (time_us - previous[0]) / 1e6 if previous is not None else 0.
        adjacent = 0.05 < dt <= 0.55
        if adjacent:
            angle = pose[2] - previous[1]
            yaw_rate = math.atan2(math.sin(angle), math.cos(angle)) / dt
        else:
            yaw_rate = 0.
        steer = math.atan(self.vehicle.wheel_base * yaw_rate / velocity[0]) if abs(velocity[0]) > 0.3 else 0.
        state = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(*pose), rear_axle_velocity_2d=StateVector2D(*velocity),
            rear_axle_acceleration_2d=StateVector2D(*acceleration), tire_steering_angle=steer,
            time_point=TimePoint(int(time_us)), vehicle_parameters=self.vehicle, is_in_auto_mode=True,
            angular_vel=yaw_rate,
        )
        if adjacent:
            candidates = rollout(tracks, state, self.simulator)
            track = choose(base, comfort(candidates, previous[2], round(dt / INTERVAL)))
            emitted = candidates[track]
        else:
            track = int(base.argmax())
            emitted = rollout(tracks[track:track+1], state, self.simulator)[0]
        return tracks[track], (time_us, pose[2], emitted)
