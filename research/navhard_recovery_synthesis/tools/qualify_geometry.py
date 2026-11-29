"""CPU qualification using pinned NAVSIM v2 geometry and reactive/nonreactive policies."""
import argparse
import copy
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['NUPLAN_MAPS_ROOT'] = '/mnt/navsim/maps'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(ROOT / 'repos/navsim'))

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.common.dataclasses import Scene, SensorConfig, Trajectory
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
from navsim.traffic_agents_policies.navsim_IDM_traffic_agents import NavsimIDMTrafficAgents

SAMPLING = TrajectorySampling(num_poses=40, interval_length=0.1)

def context(row, synthetic):
    if synthetic:
        frames = pickle.load(open(row['metadata_path'], 'rb'))
        # Public SimScale has no lidar. Scene eagerly calls Path before its
        # no-sensors branch; normalize only the unused missing path, not states.
        frames = [dict(frame, lidar_path=frame.get('lidar_path') or '') for frame in frames]
    else:
        index = row['current_index']
        frames = pickle.load(open(row['log_path'], 'rb'))[index-3:index+9]
    assert len(frames) == 12
    scene = Scene.from_scene_dict_list(frames, Path('/nonexistent-unused-sensors'), 4, 8,
                                     SensorConfig.build_no_sensors())
    scenario = NavSimScenario(scene, '/mnt/navsim/maps', 'nuplan-maps-v1.0')
    processor = MetricCacheProcessor(None, False, SAMPLING)
    cache = processor.compute_metric_cache(scenario)
    # Official processor infers synthetic from len(token)==17. SimScale tokens
    # have a different public suffix, so use audited source provenance explicitly.
    cache.scene_type = SceneFrameType.SYNTHETIC if synthetic else SceneFrameType.ORIGINAL
    if synthetic:
        cache.human_trajectory = None
    teacher = scene.get_future_trajectory(8).poses
    assert teacher.shape == (8, 3) and np.isfinite(teacher).all()
    return cache, teacher

def policy(reactive):
    if not reactive:
        return LogReplayTrafficAgents(SAMPLING)
    path = ROOT / 'repos/navsim/navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml'
    cfg = OmegaConf.load(path)
    # Hydra's _convert_=all would turn an injected sampling dataclass into a dict.
    return NavsimIDMTrafficAgents(SAMPLING, instantiate(cfg.reactive.idm_agents_observation))

def score(cache, poses, reactive=False):
    # Raw physical diagnostics use no human penalty filter for either source.
    # This is a one-frame NAVSIM v2 component score, not official two-stage EPDMS.
    scorer = PDMScorer(SAMPLING, PDMScorerConfig(human_penalty_filter=False))
    frame, simulated = pdm_score(copy.deepcopy(cache), Trajectory(np.asarray(poses, dtype=np.float64)),
                                 SAMPLING, PDMSimulator(SAMPLING), scorer, policy(reactive))
    values = {k: float(v) for k, v in frame.iloc[0].items() if np.isscalar(v)}
    assert all(np.isfinite(v) for v in values.values())
    assert simulated.shape == (41, 11) and np.isfinite(simulated).all(), simulated.shape
    return values

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    nominal = json.loads((ROOT / 'data/manifests/nominal_qualification.json').read_text())['rows'][0]
    synthetic = json.loads((ROOT / 'data/manifests/simscale_shard0_metadata.json').read_text())['rows'][0]
    results = []
    for kind, row in [('nominal', nominal), ('synthetic', synthetic)]:
        t = time.monotonic()
        cache, teacher = context(row, kind == 'synthetic')
        context_seconds = time.monotonic() - t
        for name, poses in [('teacher', teacher), ('stationary_target', np.zeros((8, 3)))]:
            for reactive in [False, True]:
                t = time.monotonic()
                metrics = score(cache, poses, reactive)
                record = {'source': kind, 'token': row['token'], 'trajectory': name,
                          'traffic_policy': 'reactive_IDM' if reactive else 'nonreactive_replay',
                          'metrics': metrics, 'score_seconds': time.monotonic()-t,
                          'context_seconds': context_seconds}
                results.append(record)
                print(json.dumps(record), flush=True)
        with (args.output / (kind + '_cache.pkl')).open('wb') as f:
            pickle.dump(cache, f)
        np.save(args.output / (kind + '_teacher.npy'), teacher)
    summary = {'status': 'passed', 'results': results, 'gpu_hours': 0,
               'scope': 'one_frame_v2_components_not_official_two_stage_EPDMS',
               'human_penalty_filter': False, 'test_data_used': False,
               'wall_seconds': time.monotonic()-start}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
