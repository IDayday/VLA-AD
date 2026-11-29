"""Build independent-teacher-qualified real controls in their original geometry.

No rendered geometry is attached to a real image. The raw 12-frame metadata is
preserved; the independent teacher is separate qualification evidence for S-only
supervision, not a replacement human trajectory or an input feature.
"""
import argparse
import json
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
from qualify_geometry import ROOT, SAMPLING, Scene, SensorConfig, NavSimScenario, MetricCacheProcessor, SceneFrameType
from build_rendered_recovery import qualified_teacher
from label_fpd_cache import atomic_json


def one(source, output):
    assert source['official_navtrain_membership'] and source['research_split'] == 'train'
    descriptor = pickle.load(open(source['path'], 'rb'))
    meta = descriptor['metadata']
    full = pickle.load(open(source['source_log_path'], 'rb'))
    i = source['source_current_index']
    frames = full[i-3:i+9]
    assert len(frames) == 12 and frames[3]['token'] == source['source_train_token']
    assert [f['token'] for f in frames] == meta['nuplan_lidar_pc_tokens'][:12]
    scene = Scene.from_scene_dict_list(frames, Path('/unused'), 4, 8, SensorConfig.build_no_sensors())
    scenario = NavSimScenario(scene, '/mnt/navsim/maps', 'nuplan-maps-v1.0')
    processor = MetricCacheProcessor(None, False, SAMPLING)
    cache = processor.compute_metric_cache(scenario)
    assert cache.scene_type == SceneFrameType.ORIGINAL and cache.human_trajectory is not None
    assert np.max(np.abs(np.asarray(cache.ego_state.rear_axle.array[:2]) - np.asarray(frames[3]['ego2global_translation'][:2]))) < 1e-7
    # Apply the same initial-overlap exclusion as the rendered-state builder.
    footprint = cache.ego_state.car_footprint.oriented_box.geometry
    overlaps = [a.track_token for a in cache.current_tracked_objects[0].tracked_objects.tracked_objects
                if a.box.geometry.intersects(footprint)]
    teacher, rollout, details = (None, None, {}) if overlaps else qualified_teacher(cache, scenario, processor)
    key = source['scene_id'] + '__source_real'
    folder = output / key
    folder.mkdir()
    result = {'key': key, 'status': 'passed', 'source_kind': 'source_real',
        'parent_scene_id': source['scene_id'], 'parent_session': source['parent_session'],
        'research_split': 'train', 'source_train_token': frames[3]['token'],
        'sensor_root': '/mnt/navsim/trainval_sensor_blobs/trainval', 'stage_id': 0,
        'initial_overlaps': overlaps, 'metadata_teacher_qualified': teacher is not None and not overlaps,
        'accepted_for_training': False, 'source_path': source['path'], 'source_log_path': source['source_log_path'],
        'remaining_gates': ['explicit finite pool and source/render qualification receipt'],
        'scope': 'Original real state and raw observations; independent teacher qualification only', **details}
    if result['metadata_teacher_qualified']:
        for name, value in [('frames.pkl', frames), ('metric_cache.pkl', cache)]:
            with (folder/name).open('wb') as f:
                pickle.dump(value, f)
        np.savez_compressed(folder/'teacher.npz', teacher=teacher, teacher_rollout_10hz=rollout)
        result.update(metadata_path=str(folder/'frames.pkl'), context_path=str(folder/'metric_cache.pkl'),
                      teacher_path=str(folder/'teacher.npz'))
    atomic_json(folder/'qualification.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest['stage'] == 'new_TRAIN_renderer_qualification' and manifest['test_data_used'] is False
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    records = []
    for source in manifest['scenes']:
        try:
            record = one(source, args.output)
        except Exception:
            record = {'key': source['scene_id']+'__source_real', 'status': 'failed',
                      'traceback': traceback.format_exc(), 'accepted_for_training': False}
        records.append(record)
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in records) else 'failed',
        'source_manifest': str(args.manifest), 'records': records, 'test_data_used': False,
        'gpu_hours': 0, 'seconds': time.monotonic()-started}
    atomic_json(args.output/'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k != 'records'}))
    assert summary['status'] == 'passed'


if __name__ == '__main__':
    main()
