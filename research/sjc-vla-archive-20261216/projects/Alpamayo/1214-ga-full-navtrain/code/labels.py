"""Online trajectory targets from DrivoR and NAVSIM v2.2 reference scorers."""
import lzma
import pickle
from pathlib import Path
import sys
from functools import lru_cache

import numpy as np

from assets import DRIVOR, ROOT, SCORING, V1_TRAIN_CACHE, V2_GROUPS, V2_RUN


@lru_cache(1)
def v1_reference():
    sys.path.insert(0, str(SCORING))
    from score import runtime
    runtime(1)
    sys.path.insert(0, str(DRIVOR))
    from navsim.agents.drivoR.score_module import compute_navsim_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    return compute_navsim_score, PDMScorer(compute_navsim_score.proposal_sampling, PDMScorerConfig())


def v1_targets(cache_path, candidates, verify=False):
    reference, cache_scorer = v1_reference()
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
    with lzma.open(cache_path, "rb") as stream:
        cache = pickle.load(stream)
    initial = cache.ego_state
    sampling = reference.proposal_sampling

    def array(trajectory):
        return reference.get_trajectory_as_array(trajectory, sampling, initial.time_point)

    states = np.stack([array(reference.transform_trajectory(reference.Trajectory(plan), initial))
                       for plan in candidates])
    progress = getattr(cache, "pdm_progress", None)
    line = cache.centerline
    scene = (cache.observation, cache.centerline, cache.route_lane_ids, cache.drivable_area_map)
    if progress is None:
        # The existing v1 cache stores the PDM reference trajectory rather than its progress.
        # Reconstruct DrivoR train_cache_processor's reference with its original metric sequence.
        states = reference.simulator.simulate_proposals(np.concatenate([array(cache.trajectory)[None], states]), initial)
        cache_scorer._reset(states[:1], *scene)
        cache_scorer._calculate_ego_area()
        cache_scorer._calculate_no_at_fault_collision()
        cache_scorer._calculate_drivable_area_compliance()
        cache_scorer._calculate_progress()
        progress = cache_scorer._progress_raw * cache_scorer._multi_metrics.prod(axis=0)
        states = states[1:]
        line = cache.centerline.linestring
    else:
        states = reference.simulator.simulate_proposals(states, initial)
    scorer = reference.scorer
    args = (cache.observation, line, cache.route_lane_ids, cache.drivable_area_map, progress)

    def compute(states):
        scorer.score_proposals(states, *args)
        multi, weighted = scorer._multi_metrics, scorer._weighted_metrics
        targets = np.stack([multi[MultiMetricIndex.NO_COLLISION], multi[MultiMetricIndex.DRIVABLE_AREA],
                            weighted[WeightedMetricIndex.DRIVING_DIRECTION], weighted[WeightedMetricIndex.TTC],
                            weighted[WeightedMetricIndex.PROGRESS], weighted[WeightedMetricIndex.COMFORTABLE]], axis=-1)
        targets[:, (0, 2)] = np.where(targets[:, (0, 2)] == .5, 0., targets[:, (0, 2)])
        return targets.astype(np.float32)

    scores = compute(states)
    if verify:
        for index in (0, 17, 46, 63):
            np.testing.assert_allclose(scores[index], compute(states[index:index+1])[0], atol=1e-7)
    return scores


@lru_cache(1)
def v2_settings():
    sys.path.insert(0, str(SCORING))
    from score import runtime, scoring
    runtime(2)
    return scoring(2)


V2_FIELDS = (
    "no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
    "time_to_collision_within_bound", "ego_progress", "traffic_light_compliance",
    "lane_keeping", "history_comfort",
)


def v2_targets(cache_path, candidates, verify=False):
    sampling, simulator, scorer, traffic = v2_settings()
    from navsim.common.dataclasses import Trajectory
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import get_trajectory_as_array, pdm_score, transform_trajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    with lzma.open(cache_path, "rb") as stream:
        cache = pickle.load(stream)
    initial = cache.ego_state

    def array(trajectory):
        return get_trajectory_as_array(trajectory, sampling, initial.time_point)

    pose_sampling = TrajectorySampling(num_poses=8, interval_length=0.5)
    plans = [Trajectory(np.asarray(x, dtype=np.float64), pose_sampling) for x in candidates]
    states = simulator.simulate_proposals(
        np.stack([array(cache.trajectory)] + [array(transform_trajectory(plan, initial)) for plan in plans]),
        initial,
    )

    def score(states, past):
        return scorer.score_proposals(states, cache.observation, cache.centerline, cache.route_lane_ids,
                                      cache.drivable_area_map, cache.map_parameters,
                                      traffic.simulate_environment(states[-1], cache), past)

    results = score(states, cache.past_human_trajectory)
    targets = np.asarray([[x.at[0, key] for key in V2_FIELDS] for x in results[1:]], dtype=np.float64)

    # The official single-candidate call normalizes against the reference and
    # that candidate only. All other metrics are candidate-local under replay.
    progress = scorer._progress_raw.copy()
    eligible = progress * scorer._multi_metrics.prod(axis=0)
    denominator = np.maximum(eligible[0], eligible[1:])
    targets[:, 4] = np.where(denominator > scorer._config.progress_distance_threshold,
                             np.clip(progress[1:] / np.maximum(denominator, 1e-10), 0, 1), 1)
    if scorer._config.human_penalty_filter and cache.scene_type == SceneFrameType.ORIGINAL:
        human = array(transform_trajectory(cache.human_trajectory, initial))
        human_sim = simulator.simulate_proposals(human[None], initial)
        human_score = score(human_sim, None)[0]
        forgiven = [i for i, key in enumerate(V2_FIELDS) if human_score.at[0, key] == 0]
        targets[:, forgiven] = 1

    if verify:
        with lzma.open(cache_path, "rb") as stream:
            check_cache = pickle.load(stream)
        for index in np.linspace(0, len(plans)-1, min(8, len(plans)), dtype=int):
            truth, _ = pdm_score(check_cache, plans[index], sampling, simulator, scorer, traffic)
            expected = np.asarray([truth.at[0, key] for key in V2_FIELDS])
            np.testing.assert_allclose(targets[index], expected, atol=1e-7, rtol=1e-7,
                                       err_msg=f"{cache_path}, candidate {index}")
    return targets.astype(np.float32)


def score_scene(group, token, log, candidates, verify=False):
    version = 2 if group in V2_GROUPS else 1
    directory = V2_RUN / "metric_cache_v2" if version == 2 else V1_TRAIN_CACHE
    relative = Path(log) / "unknown" / token / "metric_cache.pkl"
    local = ROOT / f"work/metric-cache-v{version}" / relative
    cache = local if local.is_file() else directory / relative
    result = v2_targets(cache, candidates, verify) if group in V2_GROUPS else v1_targets(cache, candidates, verify)
    if len(result) != 64 or not np.isfinite(result).all():
        raise ValueError(f"Invalid labels for {token}: {result.shape}")
    if group in V2_GROUPS and ((result < 0) | (result > 1)).any():
        raise ValueError(f"v2 labels out of range for {token}")
    return result
