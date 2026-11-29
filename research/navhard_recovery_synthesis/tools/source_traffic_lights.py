"""Observed source-light schedules under the pinned NAVSIM interpolation.

Missing connectors remain unobserved. These maps define a declared source-status
pseudo-world, not a claim of complete real-world signal truth.
"""
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor

PROTOCOL = 'source_status_NAVSIM_style_pseudo_simulation_v1'


def status_rows_to_maps(rows):
    result = []
    for statuses in rows:
        mapping = {kind: [] for kind in TrafficLightStatusType}
        seen = set()
        for item in statuses:
            token = str(item.lane_connector_id)
            assert token not in seen, f'Duplicate source signal {token}'
            seen.add(token)
            mapping[item.status].append(token)
        result.append(mapping)
    return result


def canonical_source_control_schedule(scenario, num_poses):
    assert num_poses > 0 and num_poses % 5 == 0
    processor = MetricCacheProcessor(None, False, TrajectorySampling(num_poses=num_poses, interval_length=.1))
    rows = processor._interpolate_traffic_light_status(scenario)
    controls = status_rows_to_maps(rows)
    assert len(controls) == num_poses + 1
    summary = {'protocol': PROTOCOL, 'steps': len(controls),
               'interpolation': 'Pinned NAVSIM nominal2Hz source lists repeated5times on10Hz grid',
               'missing_connector_semantics': 'Unobserved; no invented green or backward color fill',
               'unobserved_controller_behavior': 'Retain the native IDM default when no signal constraint is supplied; this does not establish physical green.',
               'controls_applied_at': 'Arrival timestep k, matching NavsimIDMAgents update convention',
               'source_frames': []}
    for k in range(0, num_poses + 1, 5):
        actual = list(scenario.get_traffic_light_status_at_iteration(k // 5))
        expected = status_rows_to_maps([actual])[0]
        assert all(controls[j] == expected for j in range(k, min(k + 5, num_poses + 1)))
        summary['source_frames'].append({'nominal_step': k,
            'timestamp_us': scenario.get_time_point(k // 5).time_us,
            'observed': [[str(x.lane_connector_id), x.status.name] for x in actual]})
    return controls, summary
