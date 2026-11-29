"""Screen edited lead/actor overlap and decision-state differences (10 Hz only)."""
import argparse
import json
import math
from pathlib import Path

from shapely.geometry import Polygon


def box(actor):
    x, y, heading = actor['center_xy_heading']
    length, width, _ = actor['length_width_height']
    c, s = math.cos(heading), math.sin(heading)
    return Polygon([(x + u*c - v*s, y + u*s + v*c)
                    for u, v in ((length/2, width/2), (length/2, -width/2),
                                 (-length/2, -width/2), (-length/2, width/2))])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.worlds.read_text())
    assert data['status'] == 'passed_component_diagnostic' and not data['test_data_used']
    lead = data['lead_token']
    results = {}
    for branch in ('native', 'lead_smooth_brake'):
        frames = data['branches'][branch]['world']
        collisions = []
        for frame in frames:
            actors = {a['track_token']: a for a in frame['actors']}
            assert lead in actors
            target = actors[lead]
            poly = box(target)
            for name, actor in actors.items():
                if name == lead:
                    continue
                # Conservative radius prefilter before exact 2D polygons.
                radius = (math.hypot(*target['length_width_height'][:2]) +
                          math.hypot(*actor['length_width_height'][:2])) / 2
                if math.dist(target['center_xy_heading'][:2], actor['center_xy_heading'][:2]) > radius:
                    continue
                area = poly.intersection(box(actor)).area
                if area > 0.01:
                    collisions.append({'step': frame['step'], 'other': name, 'area_m2': area})
        frame = frames[25]
        actor = next(a for a in frame['actors'] if a['track_token'] == lead)
        results[branch] = {
            'lead_other_actor_overlap_frames': collisions,
            'decision_speed_mps': math.hypot(*actor['velocity_xy']),
            'decision_lead_xy_heading': actor['center_xy_heading'],
            'decision_ego_state': frame['ego_rear_axle_state'],
            'ego_collision_instances': data['branches'][branch]['checks']['ego_collision_instances'],
        }
    assert results['native']['decision_ego_state'] == results['lead_smooth_brake']['decision_ego_state']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {'status': 'completed_lead_overlap_screen', 'source': str(args.worlds.resolve()),
              'accepted_for_training': False, 'test_data_used': False, 'lead_token': lead,
              'scope': '10 Hz lead versus other logged/simulated actor boxes only; excludes ego, '
                       'other pair combinations, swept-volume, unobserved actors and visual quality',
              'branches': results}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: {'lead_other_actor_overlap_frames': len(v['lead_other_actor_overlap_frames']),
                          'decision_speed_mps': v['decision_speed_mps']}
                      for k, v in results.items()}))


if __name__ == '__main__':
    main()
