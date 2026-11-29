"""CPU source/teacher footprint-corridor signal-control gate.

This checks map control, never visual lamp state. Actual image review is separate.
"""
import argparse
import copy
import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np
from qualify_geometry import SAMPLING, PDMSimulator, Trajectory
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
from shapely.geometry import LineString, Point, box
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, StopLineType
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api


def corridor(map_api, xy, radius):
    xy = np.asarray(xy, dtype=np.float64)
    assert xy.ndim == 2 and xy.shape[1] == 2 and len(xy) >= 2 and np.isfinite(xy).all()
    low, high = xy.min(axis=0), xy.max(axis=0)
    center = (low + high) / 2
    query_radius = float(np.max(high - low) / 2 + radius)
    line = LineString(xy) if np.any(xy != xy[0]) else Point(xy[0])
    layers = [SemanticMapLayer.LANE_CONNECTOR, SemanticMapLayer.STOP_LINE]
    # Native connector proximity uses a different geometry from obj.polygon.
    # Select candidates from the actual polygon layer used by that property;
    # otherwise a connector can enter the tube without entering the query set.
    query_square = box(center[0] - query_radius, center[1] - query_radius,
                       center[0] + query_radius, center[1] + query_radius)
    polygon_layer = map_api._load_vector_map_layer(map_api._LANE_CONNECTOR_POLYGON_LAYER)
    assert polygon_layer['lane_connector_fid'].is_unique
    candidates = polygon_layer[polygon_layer.geometry.intersects(query_square)]
    connectors = [map_api.get_map_object(str(fid), SemanticMapLayer.LANE_CONNECTOR)
                  for fid in candidates['lane_connector_fid']]
    assert all(obj is not None for obj in connectors)
    objects = map_api.get_proximal_map_objects(Point2D(*center), query_radius,
                                             [SemanticMapLayer.STOP_LINE])
    objects[SemanticMapLayer.LANE_CONNECTOR] = connectors
    rows = []
    for layer in layers:
        assert layer in objects
        for obj in objects[layer]:
            distance = float(obj.polygon.distance(line))
            assert math.isfinite(distance)
            if distance > radius:
                continue
            record = {'layer': layer.name, 'id': str(obj.id), 'distance_m': distance}
            if layer == SemanticMapLayer.LANE_CONNECTOR:
                record['signal_controlled'] = bool(obj.has_traffic_lights())
            else:
                kind = StopLineType(int(obj.stop_line_type))
                record.update(stop_line_type=int(kind), stop_line_type_name=kind.name,
                              signal_controlled=kind == StopLineType.TRAFFIC_LIGHT)
            rows.append(record)
    return {'passed': not any(r['signal_controlled'] for r in rows),
            'relevant_controls': rows, 'radius_m': radius, 'query_center_xy': center.tolist(),
            'query_square_radius_m': query_radius, 'path_length_m': float(line.length),
            'connector_candidate_layer': map_api._LANE_CONNECTOR_POLYGON_LAYER,
            'connector_id_column': 'lane_connector_fid',
            'state_count': len(xy), 'first_xy': xy[0].tolist(), 'last_xy': xy[-1].tolist()}


def scored_teacher_rollout(cache, target):
    """Recover the ego path actually evaluated by native pdm_score.

    The saved target-producing rollout is sampled into eight target poses.
    Native scoring tracks that target again; the two paths need not coincide.
    Use the native reference/candidate pair, just as canonical scoring does.
    """
    cache = copy.deepcopy(cache)
    target = np.asarray(target, dtype=np.float64)
    assert target.shape == (8, 3) and np.isfinite(target).all()
    reference = get_trajectory_as_array(cache.trajectory, SAMPLING, cache.ego_state.time_point)
    desired = get_trajectory_as_array(transform_trajectory(Trajectory(target), cache.ego_state),
                                      SAMPLING, cache.ego_state.time_point)
    simulated = PDMSimulator(SAMPLING).simulate_proposals(np.stack([reference, desired]), cache.ego_state)
    assert simulated.shape == (2, 41, 11) and np.isfinite(simulated).all()
    return simulated[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--qualification', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert not args.output.exists()
    q = json.loads(args.qualification.read_text())
    assert q['status'] == 'passed' and q['test_data_used'] is False
    if 'source_render_summary' in q:
        renders = json.loads(Path(q['source_render_summary']).read_text())
        manifest = json.loads(Path(renders['manifest']).read_text())
    else:
        assert all(r.get('source_kind') == 'source_real' for r in q['records'])
        manifest = json.loads(Path(q['source_manifest']).read_text())
    assert manifest['stage'] == 'new_TRAIN_renderer_qualification' and manifest['test_data_used'] is False
    source_rows = {r['scene_id']: r for r in manifest['scenes']}
    params = get_pacifica_parameters()
    vehicle_radius = math.hypot(max(params.front_length, params.rear_length), params.width / 2)
    source_radius = vehicle_radius + max(abs(x) for x in manifest['offsets_m'])
    records, source_checks = [], {}
    for row in q['records']:
        if not row.get('metadata_teacher_qualified'):
            records.append({'key': row['key'], 'passed': False, 'reason': 'teacher_not_qualified'})
            continue
        sid = row['key'].rsplit('__', 1)[0]
        src = source_rows[sid]
        assert src['research_split'] == 'train' and src['official_navtrain_membership']
        scene = pickle.load(open(src['path'], 'rb'))
        meta = scene['metadata']
        originals = [meta['openscene_data_infos_dict'][t] for t in meta['nuplan_lidar_pc_tokens'][:12]]
        map_name = originals[3]['map_location']
        map_api = get_maps_api('/mnt/navsim/maps', 'nuplan-maps-v1.0', map_name)
        if sid not in source_checks:
            xy = np.asarray([f['ego2global_translation'][:2] for f in originals])
            source_checks[sid] = {'current_through_future': corridor(map_api, xy[3:12], source_radius),
                                 'history_through_future': corridor(map_api, xy, source_radius)}
        frames = pickle.load(open(row['metadata_path'], 'rb'))
        assert frames[3]['map_location'] == map_name
        teacher_data = np.load(row['teacher_path'])
        trajectory = teacher_data['teacher_rollout_10hz']
        assert trajectory.shape == (41, 11) and np.isfinite(trajectory).all()
        assert np.max(np.abs(trajectory[0, :2] - np.asarray(frames[3]['ego2global_translation'][:2]))) < 1e-7
        target_producing_check = corridor(map_api, trajectory[:, :2], vehicle_radius)
        cache = pickle.load(open(row['context_path'], 'rb'))
        scored_trajectory = scored_teacher_rollout(cache, teacher_data['teacher'])
        assert np.max(np.abs(scored_trajectory[0, :2] - trajectory[0, :2])) < 1e-7
        scored_check = corridor(map_api, scored_trajectory[:, :2], vehicle_radius)
        source_check = source_checks[sid]
        passed = target_producing_check['passed'] and scored_check['passed'] and all(x['passed'] for x in source_check.values())
        records.append({'key': row['key'], 'passed': passed, 'map_name': map_name,
                        'source_checks': source_check,
                        'target_producing_rollout_10hz_check': target_producing_check,
                        'canonical_scored_rollout_10hz_check': scored_check,
                        'target_producing_vs_scored_max_xy_distance_m': float(np.linalg.norm(trajectory[:, :2] - scored_trajectory[:, :2], axis=1).max()),
                        'canonical_scored_xy_heading': scored_trajectory[:, :3].tolist()})
    assert records
    result = {'status': 'passed' if all(r['passed'] for r in records) else 'rejected_signal_control_or_teacher',
        'source_qualification': str(args.qualification.resolve()),
        'source_qualification_sha256': hashlib.sha256(args.qualification.read_bytes()).hexdigest(),
        'records': records,
        'vehicle_enclosing_radius_m': vehicle_radius, 'source_max_offset_m': source_radius - vehicle_radius,
        'test_data_used': False, 'gpu_hours': 0,
        'schema_version': 3,
        'scope': 'Native map-control footprint tubes for source, target-producing rollout, and canonical scored rollout separately; not visual state, all-candidate safety or full sample acceptance'}
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({'status': result['status'], 'records': len(records), 'passed': sum(r['passed'] for r in records)}))


if __name__ == '__main__':
    main()
