"""Score with the frozen v1 scorer and tap the actual simulated states."""
from dataclasses import asdict
import lzma
import pickle
from unittest.mock import patch

import numpy as np

from nav_run import scoring_runtime


class Scoring:
    def __init__(self):
        _, scoring = scoring_runtime(1)
        self.sampling, self.simulator, self.scorer, _ = scoring(1)

    def __call__(self, case, plan, *, diagnose=False):
        from navsim.common.dataclasses import Trajectory
        from navsim.evaluate.pdm_score import pdm_score
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

        with lzma.open(case["scoring"]["cache_v1"], "rb") as stream:
            cache = pickle.load(stream)
        capture = {}
        call = self.simulator.simulate_proposals

        def record(proposals, initial_state):
            evaluated = call(proposals, initial_state)
            capture.update(reference=proposals, simulation=evaluated)
            return evaluated

        trajectory = Trajectory(np.asarray(plan), TrajectorySampling(num_poses=8, interval_length=0.5))
        with patch.object(self.simulator, "simulate_proposals", record):
            metrics = {k: float(v) for k, v in asdict(
                pdm_score(cache, trajectory, self.sampling, self.simulator, self.scorer)
            ).items()}
        start = cache.ego_state.rear_axle
        c, s = np.cos(start.heading), np.sin(start.heading)
        turning = np.array([[c, -s], [s, c]])

        def local_poses(array):
            xy = (array[:, :2] - [start.x, start.y]) @ turning
            yaw = (array[:, 2] - start.heading + np.pi) % (2 * np.pi) - np.pi
            return np.column_stack((xy, yaw)).tolist()

        states = capture["simulation"][1]
        reference = capture["reference"][1]
        result = {"metrics": metrics, "reference_poses": local_poses(reference),
                  "simulated_poses": local_poses(states), "interval_s": self.sampling.interval_length,
                  "max_tracking_error_m": float(np.linalg.norm(states[:, :2] - reference[:, :2], axis=1).max()),
                  "simulated_events": self.events()}
        ttc = self.scorer.time_to_ttc_infraction(1)
        result["first_ttc_s"] = float(ttc) if np.isfinite(ttc) else None
        if diagnose:
            result["submitted_reference_metrics"] = self.reference_metrics(cache, capture["reference"])
            result["reference_events"] = self.events()
        return result

    def events(self):
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex

        interval = self.sampling.interval_length
        collision = self.scorer.time_to_at_fault_collision(1)
        offroad = np.flatnonzero(self.scorer._ego_areas[1, :, EgoAreaIndex.NON_DRIVABLE_AREA])
        return {"at_fault_collision_s": float(collision) if np.isfinite(collision) else None,
                "first_offroad_s": float(offroad[0] * interval) if len(offroad) else None}

    def reference_metrics(self, cache, states):
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex

        scores = self.scorer.score_proposals(states, cache.observation, cache.centerline, cache.route_lane_ids,
                                             cache.drivable_area_map)
        return {"score": float(scores[1]),
                "time_to_collision_within_bound": float(self.scorer._weighted_metrics[WeightedMetricIndex.TTC, 1]),
                "ego_progress": float(self.scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, 1]),
                "no_at_fault_collisions": float(self.scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, 1]),
                "drivable_area_compliance": float(self.scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, 1])}
