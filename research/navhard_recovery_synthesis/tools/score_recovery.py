"""NAVSIM-v2 raw one-frame replay diagnostics with canonical pairwise progress."""
import argparse
import copy
import json
import pickle
import time
from pathlib import Path

from qualify_geometry import ROOT, SAMPLING, PDMSimulator, PDMScorer, PDMScorerConfig, Trajectory, LogReplayTrafficAgents, score
import numpy as np
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex

def score_pool(cache, trajectories):
    """Batch only geometry; normalize every candidate against its own PDM pair.

    Background replay is independent of the candidate, so its filtered tracks
    are shared. This function must not be used for reactive IDM trajectories.
    Human penalty filtering is intentionally disabled for raw TRAIN diagnostics.
    """
    cache = copy.deepcopy(cache)
    trajectories = np.asarray(trajectories, dtype=np.float64)
    assert trajectories.ndim == 3 and trajectories.shape[1:] == (8, 3)
    assert np.isfinite(trajectories).all()
    states = [get_trajectory_as_array(cache.trajectory, SAMPLING, cache.ego_state.time_point)]
    states.extend(get_trajectory_as_array(transform_trajectory(Trajectory(p), cache.ego_state),
                                          SAMPLING, cache.ego_state.time_point) for p in trajectories)
    simulated = PDMSimulator(SAMPLING).simulate_proposals(np.stack(states), cache.ego_state)
    detections = LogReplayTrafficAgents(SAMPLING).simulate_environment(simulated[1], cache)
    cfg = PDMScorerConfig(human_penalty_filter=False)
    scorer = PDMScorer(SAMPLING, cfg)
    frames = scorer.score_proposals(simulated, cache.observation, cache.centerline,
                                   cache.route_lane_ids, cache.drivable_area_map, cache.map_parameters,
                                   detections, cache.past_human_trajectory)
    multiplicative = scorer._multi_metrics.prod(axis=0)
    raw_progress = scorer._progress_raw
    masked_progress = raw_progress * multiplicative
    # pdm_score uses exactly [PDM-reference, one candidate]. An all-candidate
    # maximum would make labels depend on unrelated proposals and change metrics.
    denominator = np.maximum(masked_progress[0], masked_progress[1:])
    progress = np.ones_like(denominator)
    active = denominator > cfg.progress_distance_threshold
    progress[active] = np.clip(raw_progress[1:][active] / denominator[active], 0.0, 1.0)
    weighted = scorer._weighted_metrics[:, 1:].copy()
    weighted[WeightedMetricIndex.PROGRESS] = progress
    weights = cfg.weighted_metrics_array
    include = np.ones(len(weights), dtype=bool)
    include[WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT] = False
    total = multiplicative[1:] * (weighted[include] * weights[include, None]).sum(axis=0) / weights[include].sum()
    results = []
    for index, frame in enumerate(frames[1:]):
        values = {key: float(value) for key,value in frame.iloc[0].items() if np.isscalar(value)}
        values['ego_progress'] = float(progress[index])
        values['pdm_score'] = float(total[index])
        assert all(np.isfinite(v) for v in values.values())
        results.append(values)
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qualification-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    start = time.monotonic()
    evidence = []
    for kind in ['nominal', 'synthetic']:
        cache = pickle.load(open(args.qualification_root/(kind+'_cache.pkl'),'rb'))
        teacher = np.load(args.qualification_root/(kind+'_teacher.npy'))
        displaced_candidate = teacher.copy()
        displaced_candidate[:,1] += 6.0
        pool = np.stack([teacher, np.zeros_like(teacher), displaced_candidate])
        t = time.monotonic()
        batched = score_pool(cache,pool)
        batched_seconds = time.monotonic()-t
        references = [score(cache,p,False) for p in pool]
        max_error = max(abs(a[k]-b[k]) for a,b in zip(batched,references) for k in a)
        assert max_error < 1e-7, (kind,max_error)
        reversed_results = score_pool(cache,pool[::-1])[::-1]
        permutation_error = max(abs(a[k]-b[k]) for a,b in zip(batched,reversed_results) for k in a)
        assert permutation_error < 1e-7, (kind,permutation_error)
        evidence.append({'source':kind,'canonical_max_absolute_error':max_error,
                         'candidate_order_max_absolute_error':permutation_error,
                         'batched_seconds':batched_seconds,'metrics':batched})
    result = {'status':'passed','scope':'canonical_one_frame_replay_component_parity_only',
              'human_penalty_filter':False,'two_frame_comfort':False,'test_data_used':False,
              'gpu_hours':0,'evidence':evidence,'wall_seconds':time.monotonic()-start}
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__ == '__main__':
    main()
