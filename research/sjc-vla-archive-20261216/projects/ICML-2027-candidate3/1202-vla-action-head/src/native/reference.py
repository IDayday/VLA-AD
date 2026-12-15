"""Inspect reference, pooled, and singleton progress under native NAVSIM tracking."""

import numpy as np


def audit(cache, plans, version, sampling, trajectory_sampling, simulator, scorer, traffic, verify):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, pdm_score, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as W

    ego = cache.ego_state

    def sampled(trajectory):
        return get_trajectory_as_array(trajectory, sampling, ego.time_point)

    trajectories = [Trajectory(np.asarray(plan, dtype=np.float64), trajectory_sampling) for plan in plans]
    states = np.stack([sampled(cache.trajectory)] + [sampled(transform_trajectory(t, ego)) for t in trajectories])
    simulated = simulator.simulate_proposals(states, ego)
    args = (cache.observation, cache.centerline, cache.route_lane_ids, cache.drivable_area_map)
    if version == "v1.1":
        pooled = scorer.score_proposals(simulated, *args)[1:]
    else:
        tracks = traffic.simulate_environment(simulated[1], cache)
        pooled = scorer.score_proposals(simulated, *args, cache.map_parameters, tracks, cache.past_human_trajectory)
        pooled = np.array([frame.at[0, "pdm_score"] for frame in pooled[1:]])
    raw = scorer._progress_raw.copy()
    multi = scorer._multi_metrics.copy()
    gates = multi.prod(axis=0)
    weighted = scorer._weighted_metrics.copy()
    weights = scorer._config.weighted_metrics_array.copy()
    threshold = scorer._config.progress_distance_threshold
    masked = raw * gates
    denominators = np.maximum(masked[0], masked[1:])
    pool_denom = masked.max()
    pool_progress = weighted[W.PROGRESS, 1:].copy()
    ego_progress_human_override = False
    human_gate_overrides = []
    if version == "v1.1":
        singleton_progress = (gates[1:] > 0).astype(np.float64)
        np.divide(masked[1:], denominators, out=singleton_progress, where=denominators > threshold)
        progress_filtered = singleton_progress.copy()
        gates_filtered = gates[1:]
    else:
        singleton_progress = np.ones_like(denominators)
        np.divide(raw[1:], denominators, out=singleton_progress, where=denominators > threshold)
        singleton_progress = np.clip(singleton_progress, 0, 1)
        progress_filtered = singleton_progress.copy()
        gates_filtered = gates[1:].copy()
        weights[W.TWO_FRAME_EXTENDED_COMFORT] = 0

        from navsim.common.enums import SceneFrameType
        if scorer._config.human_penalty_filter and cache.scene_type == SceneFrameType.ORIGINAL:
            human_sample = sampled(transform_trajectory(cache.human_trajectory, ego))[None]
            human = simulator.simulate_proposals(human_sample, ego)
            human_tracks = traffic.simulate_environment(human[0], cache)
            human_result = scorer.score_proposals(human, *args, cache.map_parameters, human_tracks)[0].iloc[0]
            if human_result["ego_progress"] == 0:
                progress_filtered.fill(1)
                ego_progress_human_override = True
            from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex as M
            # Reuse the original pooled gates for the denominator. Official final metrics
            # apply the human penalty filter after normalization.
            gates_after = np.ones_like(gates_filtered)
            for name, index in (("no_at_fault_collisions", M.NO_COLLISION),
                                ("drivable_area_compliance", M.DRIVABLE_AREA),
                                ("driving_direction_compliance", M.DRIVING_DIRECTION),
                                ("traffic_light_compliance", M.TRAFFIC_LIGHT_COMPLIANCE)):
                if human_result[name] != 0:
                    gates_after *= multi[index, 1:]
                else:
                    human_gate_overrides.append(name)
            gates_filtered = gates_after
            for name, index in (("time_to_collision_within_bound", W.TTC), ("lane_keeping", W.LANE_KEEPING),
                                ("history_comfort", W.HISTORY_COMFORT)):
                if human_result[name] == 0:
                    weighted[index, 1:] = 1

    weighted[W.PROGRESS, 1:] = progress_filtered
    singleton_score = gates_filtered * (weighted[:, 1:] * weights[:, None]).sum(axis=0) / weights.sum()
    independent = {}
    for i, trajectory in enumerate(trajectories[:verify]):
        if version == "v1.1":
            result = pdm_score(cache, trajectory, sampling, simulator, scorer)
            independently_scored = (result.ego_progress, result.score)
        else:
            result, _ = pdm_score(cache, trajectory, sampling, simulator, scorer, traffic)
            row = result.iloc[0]
            final = row["multiplicative_metrics_prod"] * (row["weighted_metrics"] * weights).sum() / weights.sum()
            independently_scored = (row["ego_progress"], final)
        np.testing.assert_allclose(independently_scored, [progress_filtered[i], singleton_score[i]], rtol=0, atol=1e-10)
        independent[i] = independently_scored

    return [{
        "candidate_raw_progress_m": raw[i + 1], "reference_raw_progress_m": raw[0],
        "candidate_raw_gate": gates[i + 1], "reference_raw_gate": gates[0],
        "candidate_masked_progress_m": masked[i + 1], "reference_masked_progress_m": masked[0],
        "progress_threshold_m": threshold, "pool_denominator_m": pool_denom,
        "singleton_denominator_m": denominators[i], "pool_progress_raw": pool_progress[i],
        "singleton_progress_raw": singleton_progress[i], "singleton_progress": progress_filtered[i],
        "ego_progress_human_override": ego_progress_human_override,
        "candidate_filtered_gate": gates_filtered[i], "human_gate_overrides": human_gate_overrides,
        "pool_score_pre_human_filter": pooled[i], "singleton_score": singleton_score[i],
        "independent_progress": independent.get(i, (np.nan, np.nan))[0],
        "independent_score": independent.get(i, (np.nan, np.nan))[1],
    } for i in range(len(plans))]
