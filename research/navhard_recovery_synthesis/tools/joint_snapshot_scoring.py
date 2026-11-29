"""Candidate-dependent NAVSIM components from a saved joint-world state.

Every candidate restores the SAME manager state. This adapter returns the full
reactive/replayed world and deliberately bypasses native IDM reinitialization.
These are custom-world component diagnostics, not official NavHard EPDMS.
"""
import copy
import json
import pickle
from pathlib import Path

from joint_world import ROOT, load_world_checkpoint, world_frame, np
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType, AGENT_TYPES
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.common.dataclasses import Scene, SensorConfig, Trajectory
from navsim.common.enums import SceneFrameType
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_state_to_state_array, state_array_to_ego_state)
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import AbstractTrafficAgentsPolicy
from navsim.evaluate.pdm_score import pdm_score, get_trajectory_as_array
from worldengine_geometry import rotation, normalize

SAMPLING = TrajectorySampling(num_poses=40, interval_length=.1)
SAFETY = ['no_at_fault_collisions', 'drivable_area_compliance', 'driving_direction_compliance',
          'traffic_light_compliance', 'time_to_collision_within_bound']


def detections_from_record(frame):
    objects = []
    for actor in frame['actors']:
        kind = TrackedObjectType[actor['kind']]
        box = OrientedBox(StateSE2(*actor['center_xy_heading']), *actor['length_width_height'])
        metadata = SceneObjectMetadata(timestamp_us=frame['timestamp_us'], token=actor['track_token'],
            track_token=actor['track_token'], track_id=None, category_name=actor['kind'])
        if kind in AGENT_TYPES:
            obj = Agent(kind, box, StateVector2D(*actor['velocity_xy']), metadata)
        else:
            obj = StaticObject(kind, box, metadata)
        objects.append(obj)
    return DetectionsTracks(TrackedObjects(objects))


class SnapshotScenario(NavSimScenario):
    """Use exact simulated ego/traffic history, retaining the source map/route."""
    def __init__(self, scene, world, sequence):
        super().__init__(scene, '/mnt/navsim/maps', 'nuplan-maps-v1.0', world.initial.car_footprint.vehicle_parameters)
        self.world = world
        self.sequence = sequence

    def _frame(self, iteration):
        index = self.world.step + 5 * iteration
        assert 0 <= index < len(self.sequence)
        return self.sequence[index]

    def get_time_point(self, iteration):
        return TimePoint(self._frame(iteration)['timestamp_us'])

    def get_ego_state_at_iteration(self, iteration):
        frame = self._frame(iteration)
        return state_array_to_ego_state(np.asarray(frame['ego_rear_axle_state']),
                                       TimePoint(frame['timestamp_us']), self.ego_vehicle_parameters)

    def get_tracked_objects_at_iteration(self, iteration, future_trajectory_sampling=None):
        assert future_trajectory_sampling is None
        return detections_from_record(self._frame(iteration))


class SnapshotCacheProcessor(MetricCacheProcessor):
    def _interpolate_gt_observation(self, scenario):
        # Already have actual 10Hz states. Do not run the native interpolator,
        # which can repeat singleton/future-entry tracks before their support.
        start = scenario.world.step
        return [detections_from_record(frame) for frame in scenario.sequence[start:start + 41]]


def build_context(worlds_path, checkpoint_path):
    report = json.loads(Path(worlds_path).read_text())
    row = report['source_row']
    assert row['research_split'] == 'train' and row['official_navtrain_membership']
    assert report['test_data_used'] is False
    world = load_world_checkpoint(checkpoint_path)
    takeover = world.step
    assert takeover >= 15 and takeover % 5 == 0
    assert report.get('takeover_step', 40) == takeover
    sequence = report['branches']['route_follow']['world']
    assert len(sequence) == takeover + 41
    assert np.array_equal(ego_state_to_state_array(world.ego), sequence[takeover]['ego_rear_axle_state'])
    with Path(row['source_log_path']).open('rb') as stream:
        source = pickle.load(stream)
    current = row['source_current_index']
    assert source[current]['token'] == row['source_train_token']
    # The source provides route/map/traffic-light metadata. Ego and actor state
    # queries below are overridden by exact saved-world values at every step.
    offset = takeover // 5
    templates = copy.deepcopy(source[current + offset - 3:current + offset + 9])
    assert len(templates) == 12
    for i, frame in enumerate(templates):
        frame['lidar_path'] = frame.get('lidar_path') or ''
        frame['token'] += '__joint_physics_context'
        frame['timestamp'] = sequence[takeover - 15 + 5 * i]['timestamp_us']
    scene = Scene.from_scene_dict_list(templates, Path('/unused'), 4, 8, SensorConfig.build_no_sensors())
    scenario = SnapshotScenario(scene, world, sequence)
    processor = SnapshotCacheProcessor(None, False, SAMPLING)
    cache = processor.compute_metric_cache(scenario)
    source_controls = getattr(world, 'traffic_controls', None)
    if source_controls is not None:
        # A new protocol must be source-derived from the original clock, not
        # a legacy empty-map snapshot relabelled after propagation.
        from source_traffic_lights import canonical_source_control_schedule, status_rows_to_maps, PROTOCOL
        horizon_steps = len(world.times) - 1
        assert horizon_steps % 5 == 0
        original_frames = copy.deepcopy(source[current - 3:current + horizon_steps // 5 + 1])
        original_scene = Scene.from_scene_dict_list(original_frames, Path('/unused'), 4,
            horizon_steps // 5, SensorConfig.build_no_sensors())
        original_scenario = NavSimScenario(original_scene, '/mnt/navsim/maps', 'nuplan-maps-v1.0')
        expected, _ = canonical_source_control_schedule(original_scenario, horizon_steps)
        assert source_controls == expected
        assert report['traffic_control_protocol'] == PROTOCOL
        window_controls = status_rows_to_maps(processor._interpolate_traffic_light_status(scenario))
        assert window_controls == source_controls[takeover:takeover + 41]
        # The pinned canonical cache omits this optional field; make the
        # custom source-aware world protocol explicit instead of claiming
        # unchanged official IDM/evaluator semantics.
        cache.traffic_light_status = window_controls
    cache.scene_type = SceneFrameType.SYNTHETIC
    cache.human_trajectory = None
    assert np.array_equal(ego_state_to_state_array(cache.ego_state), ego_state_to_state_array(world.ego))
    assert cache.timepoint == world.ego.time_point
    # Native relative progress also depends on an independently simulated PDM
    # reference. Keep its scope visible rather than assuming a safe candidate
    # makes this reference valid. Never silently substitute a new reference.
    from qualify_joint_traffic import checks
    reference = get_trajectory_as_array(cache.trajectory, SAMPLING, world.ego.time_point)
    executed = PDMSimulator(SAMPLING).simulate_proposals(reference[None], world.ego)[0]
    reference_policy = SnapshotTrafficPolicy(world)
    reference_policy.simulate_environment(executed, cache)
    qualification = checks(reference_policy.last_world_frames, scenario.map_api, world.initial, source_controls)
    cache._normalization_reference_scope = {
        'signal_assumption_passed': qualification['signal_assumption_passed'],
        'valid_for_declared_protocol': qualification['metric_protocol_valid'],
        'metric_protocol': qualification['metric_protocol'],
        'checks': qualification,
        'scope': 'Reference numeric scope under the declared protocol, not reference safety or official EPDMS. Source-status worlds retain unobserved signals and do not claim complete physical truth.'}
    return world, scenario, processor, cache


class SnapshotTrafficPolicy(AbstractTrafficAgentsPolicy):
    def __init__(self, world):
        self.future_trajectory_sampling = SAMPLING
        self.snapshot_bytes = pickle.dumps(world)
        self.initial_state = ego_state_to_state_array(world.ego)
        self.last_world_frames = None

    def get_list_of_simulated_object_types(self):
        return [TrackedObjectType.VEHICLE]

    def simulate_traffic_agents(self, simulated_ego_states, metric_cache):
        raise NotImplementedError('Use the full-world simulate_environment adapter')

    def simulate_environment(self, simulated_ego_states, metric_cache):
        assert simulated_ego_states.shape == (41, 11)
        assert np.max(np.abs(simulated_ego_states[0] - self.initial_state)) < 1e-8
        assert np.array_equal(ego_state_to_state_array(metric_cache.ego_state), self.initial_state)
        world = pickle.loads(self.snapshot_bytes)
        assert world.step + 40 < len(world.logged)
        objects, ids = world.snapshot_objects(world.step)
        frames = [world_frame(world.ego, objects, world.step, ids)]
        detections = [DetectionsTracks(TrackedObjects(objects))]
        for next_state in simulated_ego_states[1:]:
            frames.append(world.advance(next_state))
            objects, _ = world.snapshot_objects(world.step)
            detections.append(DetectionsTracks(TrackedObjects(objects)))
        assert len(frames) == len(detections) == 41
        self.last_world_frames = frames
        return detections


def evaluate_candidate(world, cache, physical_local_poses):
    policy = SnapshotTrafficPolicy(world)
    scorer = PDMScorer(SAMPLING, PDMScorerConfig(human_penalty_filter=False))
    result, simulated = pdm_score(copy.deepcopy(cache), Trajectory(np.asarray(physical_local_poses)),
                                  SAMPLING, PDMSimulator(SAMPLING), scorer, policy)
    metrics = {k: float(v) for k, v in result.iloc[0].items() if np.isscalar(v)}
    # Row-wise, pre-normalization route progress is independent of the other
    # reference row. This is ego-center start/end centerline projection in m.
    metrics['raw_route_progress_m'] = float(scorer._progress_raw[1])
    assert all(np.isfinite(v) for v in metrics.values())
    assert policy.last_world_frames is not None
    return metrics, simulated, policy.last_world_frames


def custom_safe_recovery_gate(metrics, physical_checks):
    """Custom finite-grid safe-recovery rule; safe braking is permitted.

    Neither native relative ego_progress nor normalized pdm_score participates.
    Rank qualified candidates by raw_route_progress_m outside this function.
    """
    return (all(metrics[k] >= 1 - 1e-8 for k in SAFETY)
            and metrics['lane_keeping'] >= 1 - 1e-8
            and metrics['history_comfort'] >= 1 - 1e-8
            and not physical_checks['ego_collision_instances']
            and physical_checks.get('metric_protocol_valid', physical_checks['signal_assumption_passed']))


def rebase_local_poses(poses, source_xy_heading, destination_xy_heading):
    """Convert model's actual-render yaw frame to the physical snapshot frame."""
    source = np.asarray(source_xy_heading)
    destination = np.asarray(destination_xy_heading)
    result = np.asarray(poses, dtype=np.float64).copy()
    absolute = result[..., :2] @ rotation(source[2]).T + source[:2]
    result[..., :2] = (absolute - destination[:2]) @ rotation(destination[2])
    result[..., 2] = normalize(result[..., 2] + source[2] - destination[2])
    return result
