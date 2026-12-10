"""Native reactive V2 labels for individual training candidates.

Each candidate is scored with the same official PDM reference, reactive IDM
policy, and human filter. Single-frame scores exclude unavailable adjacent EC;
they must never be presented as complete one-stage EPDMS.
"""
from pathlib import Path
import sys

SOURCE = Path('/mnt/project/navhard-recovery-research-20261124T170555Z/repos/navsim')
sys.path.insert(0, str(SOURCE))
sys.path.insert(1, '/mnt/project/navhard-recovery-research-20261124T170555Z/repos/ChainFlow-VLA/nuplan-devkit')

import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


COMPONENT_KEYS = ('no_at_fault_collisions', 'drivable_area_compliance',
                  'driving_direction_compliance', 'traffic_light_compliance',
                  'ego_progress', 'time_to_collision_within_bound',
                  'lane_keeping', 'history_comfort')


class OfficialV2TrainingOracle:
    def __init__(self, output, memoize_human_reference=False, memoize_native_geometries=False,
                 split='navtrain'):
        if split not in ('navtrain', 'navtest'):
            raise ValueError('native candidate scoring requires a declared data split')
        with initialize_config_dir(version_base=None,
                config_dir=str(SOURCE/'navsim/planning/script/config/pdm_scoring')):
            cfg = compose(config_name='default_run_pdm_score_from_submission',
                          overrides=['train_test_split='+split, 'output_dir='+str(output)])
        self.simulator = instantiate(cfg.simulator)
        self.scorer = instantiate(cfg.scorer)
        self.traffic = instantiate(cfg.traffic_agents_policy.reactive, self.simulator.proposal_sampling)
        self.sampling = TrajectorySampling(num_poses=8, interval_length=.5)
        self.memoize_human_reference = memoize_human_reference
        self.last_reference_memo_stats = None
        self.memoize_native_geometries = memoize_native_geometries
        self.last_geometry_memo_stats = None

    def score(self, context, trajectories):
        if not self.memoize_native_geometries:
            return self._score(context, trajectories)
        from tools.qwen_drive_64.native_geometry_memo import NativeGeometryMemo
        memo = NativeGeometryMemo()
        try:
            with memo:
                return self._score(context, trajectories)
        finally:
            self.last_geometry_memo_stats = dict(memo.stats)

    def _score(self, context, trajectories):
        trajectories = np.asarray(trajectories, dtype=np.float64)
        if (trajectories.ndim != 3 or trajectories.shape[1:] != (8, 3)
                or not 1 <= len(trajectories) <= 64 or not np.isfinite(trajectories).all()):
            raise ValueError('V2 supervision requires actual finite generated candidate coordinates')
        rows, states = [], []
        simulator, scorer, traffic = self.simulator, self.scorer, self.traffic
        memo = None
        if self.memoize_human_reference:
            from tools.qwen_drive_64.native_human_reference_memo import HumanReferenceMemo
            memo = HumanReferenceMemo(context, simulator, scorer, traffic)
            simulator, scorer, traffic = memo.simulator, memo.scorer, memo.traffic
        for poses in trajectories:
            row, simulated = pdm_score(metric_cache=context,
                model_trajectory=Trajectory(poses, self.sampling),
                future_sampling=self.simulator.proposal_sampling,
                simulator=simulator, scorer=scorer,
                traffic_agents_policy=traffic)
            rows.append(row)
            states.append(simulated)
        self.last_reference_memo_stats = dict(memo.stats) if memo is not None else None
        frame = pd.concat(rows, ignore_index=True)
        multiplicative = frame['multiplicative_metrics_prod'].to_numpy(dtype=np.float64)
        weighted = np.stack(frame['weighted_metrics'].to_numpy())
        weights = np.stack(frame['weighted_metrics_array'].to_numpy())
        frame['two_frame_extended_comfort'] = np.nan
        final = compute_final_scores(frame)
        components = final[list(COMPONENT_KEYS)].to_numpy(dtype=np.float32)
        totals = final['score'].to_numpy(dtype=np.float32)
        if not np.isfinite(totals).all() or not np.isfinite(components).all():
            raise FloatingPointError('official V2 candidate labeling produced undefined single-frame labels')
        return dict(v2_single_frame_total=totals,
                    v2_component_values=components,
                    v2_component_mask=np.isfinite(components),
                    v2_multiplicative_product=multiplicative,
                    v2_weighted_metrics=weighted,
                    v2_weighted_metric_weights=weights,
                    # Keep native precision for the exact official adjacent
                    # helper, which crops before smoothing/differentiating.
                    ego_simulated_states=np.stack(states))
