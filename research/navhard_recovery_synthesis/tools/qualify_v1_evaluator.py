"""Pinned official v1 CPU evaluator qualification on one original TRAIN state.

Build its native five-second scoring cache from raw14 frames. Compare fresh
serial scoring, scorer/cache reuse in reversed order, and two process workers.
This does not open official TEST data or modify existing v2 qualification data.
"""
import argparse
import concurrent.futures
from dataclasses import asdict
import json
import lzma
import multiprocessing
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

from c1_data_contract import ROOT, file_ref, load_input_manifest, verify_cached_identity, verify_ref
V1 = ROOT / 'repos/navsim-v1.1'
PIN = '3e8291bfa89ff247231e0227778840cd0a036896'
sys.path.insert(0, str(V1))
# Native dataclasses capture the map root at import, before NavSimScenario is
# constructed. Pin it here as well as in the scenario constructor below.
os.environ['NUPLAN_MAPS_ROOT'] = '/mnt/navsim/maps'
os.environ['NUPLAN_MAP_VERSION'] = 'nuplan-maps-v1.0'
import navsim
import numpy as np
import torch
from navsim.common.dataclasses import Scene, SensorConfig, Trajectory
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


def nested_equal(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc')
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(nested_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(nested_equal(x, y) for x, y in zip(a, b))
    return a == b


def native_score(cache, poses, simulator=None, scorer=None):
    sampling = TrajectorySampling(num_poses=40, interval_length=.1)
    result = asdict(pdm_score(cache, Trajectory(np.asarray(poses, dtype=np.float64)), sampling,
                             simulator or PDMSimulator(sampling), scorer or PDMScorer(sampling)))
    assert len(result) == 7 and all(np.isfinite(v) for v in result.values())
    return {k: float(v) for k, v in result.items()}


def process_one(payload):
    assert Path(navsim.__file__).resolve().is_relative_to(V1)
    name, cache_path, poses = payload
    with lzma.open(cache_path, 'rb') as f:
        cache = pickle.load(f)
    return name, native_score(cache, poses), os.getpid()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--cache-summary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only qualification'
    assert Path(navsim.__file__).resolve().is_relative_to(V1)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=V1, text=True).strip() == PIN
    manifest = load_input_manifest(args.manifest)
    assert len(manifest['records']) == 4
    real = [r for r in manifest['records'] if r['source_kind'] == 'source_real']
    assert len(real) == 1
    row = real[0]
    cache_summary = json.loads(args.cache_summary.read_text())
    assert cache_summary['schema'] == 'c1_frozen_cache_v1' and cache_summary['status'] == 'passed'
    assert cache_summary['test_data_used'] is False and cache_summary['optimizer_updates'] == 0
    assert cache_summary['input_manifest_sha256'] == file_ref(args.manifest)['sha256']
    items = [r for r in cache_summary['records'] if r['key'] == row['key']]
    assert len(items) == 1
    verify_ref({'path': items[0]['path'], 'sha256': items[0]['sha256']})
    data = torch.load(items[0]['path'], map_location='cpu', weights_only=False)
    verify_cached_identity(row, data, cache_summary['input_manifest_sha256'])
    qualification = json.loads(verify_ref(row['qualification_summary']).read_text())
    q = next(r for r in qualification['records'] if r['key'] == row['key'])
    raw_path = Path(q['source_log_path'])
    raw = pickle.load(raw_path.open('rb'))
    indices = [i for i, f in enumerate(raw) if f['token'] == row['source_train_token']]
    assert len(indices) == 1
    current = indices[0]
    assert 3 <= current < len(raw) - 10
    frames = raw[current-3:current+11]
    assert len(frames) == 14
    assert nested_equal(frames[:12], pickle.load(Path(row['metadata_path']).open('rb')))
    times = np.asarray([f['timestamp'] for f in frames], dtype=np.int64)
    assert np.max(np.abs(times - (times[3] + np.arange(-3, 11) * 500000))) <= 50000
    prediction = data['selected'][0].float().numpy().astype(np.float64)
    assert prediction.shape == (8, 3) and np.isfinite(prediction).all()
    altered = prediction.copy(); altered[:, 1] += 6.
    trajectories = {'released': prediction, 'stationary': np.zeros_like(prediction), 'lateral_plus6m': altered}
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    scene = Scene.from_scene_dict_list(frames, Path('/unused'), 4, 10, SensorConfig.build_no_sensors())
    scenario = NavSimScenario(scene, '/mnt/navsim/maps', 'nuplan-maps-v1.0')
    processor = MetricCacheProcessor(str(args.output/'native_metric_cache'), True)
    processor.compute_metric_cache(scenario)
    paths = list((args.output/'native_metric_cache').rglob('metric_cache.pkl'))
    assert len(paths) == 1
    cache_path = paths[0]
    with lzma.open(cache_path, 'rb') as f:
        cache = pickle.load(f)
    assert cache.ego_state.time_point.time_us == frames[3]['timestamp']
    payloads = [(name, str(cache_path), poses) for name, poses in trajectories.items()]
    serial_rows = [process_one(x) for x in payloads]
    serial = {name: metrics for name, metrics, pid in serial_rows}
    sampling = TrajectorySampling(num_poses=40, interval_length=.1)
    simulator, scorer = PDMSimulator(sampling), PDMScorer(sampling)
    reused = {name: native_score(cache, poses, simulator, scorer)
              for name, poses in reversed(list(trajectories.items()))}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        parallel_rows = list(pool.map(process_one, payloads))
    parallel = {name: metrics for name, metrics, pid in parallel_rows}
    worker_pids = sorted({pid for name, metrics, pid in parallel_rows})
    assert all(pid != os.getpid() for pid in worker_pids)
    assert set(serial) == set(reused) == set(parallel) == set(trajectories)
    reuse_error = max(abs(serial[k][m] - reused[k][m]) for k in serial for m in serial[k])
    parallel_error = max(abs(serial[k][m] - parallel[k][m]) for k in serial for m in serial[k])
    assert reuse_error == parallel_error == 0
    report = {'status': 'passed_native_v1_train_engineering_only', 'source_token': row['source_train_token'],
        'parent_session': row['parent_session'], 'test_data_used': False, 'optimizer_updates': 0, 'gpu_hours': 0,
        'navsim_commit': PIN, 'import_path': navsim.__file__, 'manifest': file_ref(args.manifest),
        'map_root': os.environ['NUPLAN_MAPS_ROOT'], 'map_version': os.environ['NUPLAN_MAP_VERSION'],
        'source_cache_summary': file_ref(args.cache_summary), 'source_prediction_cache': file_ref(items[0]['path']),
        'source_raw_log': file_ref(raw_path), 'native_metric_cache': file_ref(cache_path),
        'raw_window_frames': 14, 'original_12_frames_unchanged': True,
        'future_frames_used_only_by_native_scoring': 10, 'model_inference_executed': False,
        'metrics': serial, 'reversed_shared_cache_scorer_max_error': reuse_error,
        'configured_two_process_pool_max_error': parallel_error, 'scored_trajectories': 3,
        'configured_pool_workers': 2, 'observed_worker_pids': worker_pids,
        'observed_participating_worker_count': len(worker_pids),
        'scope': 'One original TRAIN source; nativev1 CPU integration and order/process parity, no officialfullpopulation or v2parity claim',
        'wall_seconds': time.monotonic()-start}
    (args.output/'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
