"""Closed-loop nuPlan geometry evaluation over the project’s frozen windows."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from dataclasses import replace
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import shapely
import tqdm
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox, in_collision
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import STATIC_OBJECT_TYPES
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.database.nuplan_db import query_session
from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import DrivableAreaComplianceStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import EgoLaneChangeStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route import EgoProgressAlongExpertRouteStatistics
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.planning.simulation.controller.abstract_controller import AbstractEgoController
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.history.simulation_history import SimulationHistory
from nuplan.planning.simulation.observation.idm import idm_agents_builder
from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
from nuplan.planning.simulation.observation.idm_agents import IDMAgents
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
from nuplan.planning.simulation.planner.log_future_planner import LogFuturePlanner
from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import StepSimulationTimeController
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


ROOT = Path(__file__).resolve().parents[1]
MAP_ROOT = ROOT / 'env/engine-maps'
CACHE = ROOT / 'tmp/engine-cache'
VEHICLE = get_pacifica_parameters()
OPEN_TYPES = ['PEDESTRIAN', 'BARRIER', 'CZONE_SIGN', 'TRAFFIC_CONE', 'GENERIC_OBJECT']
# Name, acceleration [m/s²], onset [s]. Before onset all six worlds coincide.
WORLDS = (('hold', 0.0, 1.0), ('coast_down', -0.7, 1.0), ('soft_brake', -1.5, 1.0),
          ('hard_brake', -3.5, 1.0), ('late_brake', -3.5, 2.0), ('pull_away', 1.5, 1.0))
# Name, acceleration [m/s²], onset [s], smooth lateral offset [m].
CONTROLS = (('expert_geometry', None, 0.0, 0.0), ('keep', 0.0, 0.0, 0.0),
            ('coast_down', -0.7, 0.0, 0.0), ('brake', -2.0, 0.0, 0.0),
            ('hard_brake', -3.5, 0.0, 0.0), ('late_brake', -3.5, 1.4, 0.0),
            ('accelerate', 1.3, 0.0, 0.0), ('left_nudge', -0.5, 0.0, 1.5),
            ('right_nudge', -0.5, 0.0, -1.5), ('left_depart', -0.2, 0.0, 3.5),
            ('right_depart', -0.2, 0.0, -3.5))
UPSTREAM_ACTIONS = ('nuplan_simple', 'nuplan_log_future', 'nuplan_idm_initial')


def sqlite_readonly(path):
    uri = Path(path).resolve(strict=True).as_uri()
    return sqlite3.connect(f'{uri}?mode=ro&immutable=1', uri=True)


# All v1.2 scenario SQL uses these two query_session functions. Pin asset access
# to read-only/immutable so the shared database cannot create journal sidecars.
query_session.sqlite3 = SimpleNamespace(connect=sqlite_readonly, Row=sqlite3.Row)
idm_agents_builder.tqdm = lambda records, **kwargs: tqdm.tqdm(records, disable=True)


class Window(NuPlanScenario):
    """A nuPlan window with local immutable input caches shared across resets."""

    def __init__(self, record, seconds):
        db = Path(record['db']).resolve(strict=True)
        super().__init__(str(CACHE), str(db), record['token'], record['timestamp_us'],
                         'controlled_following', str(MAP_ROOT), 'nuplan-maps-v1.0', record['city'],
                         ScenarioExtractionInfo(scenario_duration=seconds + 0.14, subsample_ratio=0.5), VEHICLE)
        self.expected_steps = round(seconds / self.database_interval) + 1
        self.time_points = tuple(super(Window, self).get_time_point(i) for i in range(self.expected_steps))
        self.ego_states = tuple(super(Window, self).get_ego_state_at_iteration(i) for i in range(self.expected_steps))
        self.detections = tuple(super(Window, self).get_tracked_objects_at_iteration(i) for i in range(self.expected_steps))
        self.signals = tuple(tuple(super(Window, self).get_traffic_light_status_at_iteration(i))
                             for i in range(self.expected_steps))
        assert self.time_points[0].time_us == record['timestamp_us'], 'anchor mismatch'
        assert all(0.06 < (b.time_us - a.time_us) / 1e6 < 0.14 for a, b in zip(self.time_points, self.time_points[1:])), 'broken frame cadence'

    @property
    @lru_cache(maxsize=8)
    def map_api(self):
        return super().map_api

    def get_number_of_iterations(self):
        return self.expected_steps

    def get_time_point(self, index):
        return self.time_points[index]

    def get_ego_state_at_iteration(self, index):
        return self.ego_states[index]

    def get_tracked_objects_at_iteration(self, index, future_trajectory_sampling=None):
        if future_trajectory_sampling is None:
            return self.detections[index]
        return super().get_tracked_objects_at_iteration(index, future_trajectory_sampling)

    def get_traffic_light_status_at_iteration(self, index):
        return iter(self.signals[index])

    @lru_cache(maxsize=8)
    def get_route_roadblock_ids(self):
        return super().get_route_roadblock_ids()

    @lru_cache(maxsize=8)
    def get_mission_goal(self):
        return super().get_mission_goal()

    def get_expert_ego_trajectory(self):
        return self.ego_states

    @lru_cache(maxsize=64)
    def get_ego_past_trajectory(self, iteration, time_horizon, num_samples=None):
        return tuple(super().get_ego_past_trajectory(iteration, time_horizon, num_samples))

    @lru_cache(maxsize=64)
    def get_past_tracked_objects(self, iteration, time_horizon, num_samples=None, future_trajectory_sampling=None):
        return tuple(super().get_past_tracked_objects(iteration, time_horizon, num_samples, future_trajectory_sampling))


def timed_profile(times, start, acceleration, onset, limit=19.0):
    age = np.maximum(times - onset, 0)
    speed = np.clip(start + age * acceleration, 0, limit)
    dt = np.diff(times, prepend=times[0])
    progress = np.cumsum(dt * (speed + np.r_[speed[0], speed[:-1]]) / 2)
    return progress, speed


def xyh(points):
    return np.asarray([[point.x, point.y, point.heading] for point in points])


def poses_at_distance(poses, distance):
    """Follow logged geometry, then continue along its terminal tangent."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
    keep = np.r_[True, np.diff(arc) > 1e-4]
    path = poses[keep].copy()
    path[:, 2] = np.unwrap(path[:, 2])
    bounded = np.column_stack([np.interp(distance, arc[keep], path[:, axis]) for axis in range(3)])
    extension = np.maximum(0.0, distance - arc[keep][-1])
    bounded[:, 0] += extension * np.cos(path[-1, 2])
    bounded[:, 1] += extension * np.sin(path[-1, 2])
    return bounded


def agent_by_id(detections, token):
    return next((x for x in detections.tracked_objects if x.track_token == token), None)


def lead_worlds(scenario, record, world_specs):
    token = record['leader']
    initial = agent_by_id(scenario.detections[0], token)
    if initial is None or not isinstance(initial, Agent):
        raise ValueError(f'Cannot find selected vehicle {token} at t0')
    times = (np.array([x.time_us for x in scenario.time_points]) - scenario.time_points[0].time_us) / 1e6
    logged = []
    for frame in scenario.detections:
        actor = agent_by_id(frame, token)
        if actor is None:
            break
        logged.append(actor.center)
    if len(logged) < 11:
        raise ValueError(f'Lead {token} lacks one continuous second of logged path')
    lead_path = xyh(logged)
    data = {}
    for name, acceleration, onset in world_specs:
        distance, velocity = timed_profile(times, record['lead_speed'], acceleration, onset)
        centers = poses_at_distance(lead_path, distance)
        actors = []
        for pose, speed, time in zip(centers, velocity, scenario.time_points):
            state = StateSE2(*pose)
            box = OrientedBox.from_new_pose(initial.box, state)
            velocities = StateVector2D(speed * np.cos(pose[2]), speed * np.sin(pose[2]))
            actors.append(Agent(initial.tracked_object_type, box, velocities,
                                replace(initial.metadata, timestamp_us=time.time_us)))
        data[name] = actors
    return data


def build_reference(scenario, times, poses, speeds):
    return InterpolatedTrajectory([
        EgoState.build_from_rear_axle(StateSE2(*pose), StateVector2D(speed, 0.0), StateVector2D(0.0, 0.0),
                                    0.0, TimePoint(int(time)), VEHICLE)
        for time, pose, speed in zip(times, poses, speeds)
    ])


def references(scenario, seconds, controls, submitted=None):
    times_s = np.arange(0, seconds + 1.21, .1)
    times = scenario.time_points[0].time_us + np.rint(times_s * 1e6).astype(np.int64)
    init = scenario.ego_states[0]
    logged = xyh([ego.rear_axle for ego in scenario.ego_states])
    world_to_ego = np.asarray([[np.cos(init.rear_axle.heading), -np.sin(init.rear_axle.heading)],
                               [np.sin(init.rear_axle.heading), np.cos(init.rear_axle.heading)]])
    if submitted is not None:
        candidates = {}
        for row in submitted:
            xyz = np.asarray(row['submitted_trajectory'], dtype=float)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
                raise ValueError('Expected finite relative x/y/heading from rear axle')
            source_t = np.asarray(row.get('times_s', np.arange(1, len(xyz) + 1) * .5))
            if len(xyz) != len(source_t) or source_t[-1] < seconds - .11:
                raise ValueError('Native candidate does not span its evaluation window')
            xyz = np.vstack([np.zeros(3), xyz])
            source_t = np.r_[0., source_t]
            local = np.column_stack([np.interp(times_s, source_t, xyz[:, axis]) for axis in range(3)])
            extra = np.maximum(0.0, times_s - source_t[-1])
            last_dt = source_t[-1] - source_t[-2]
            local[:, :2] += extra[:, None] * (xyz[-1, :2] - xyz[-2, :2]) / last_dt
            local[:, :2] = local[:, :2] @ world_to_ego.T + logged[0, :2]
            local[:, 2] = np.interp(times_s, source_t, np.unwrap(xyz[:, 2])) + logged[0, 2]
            speed = np.linalg.norm(np.gradient(local[:, :2], .1, axis=0), axis=1)
            candidates[str(row['candidate_index'])] = build_reference(scenario, times, local, speed)
        if len(candidates) != len(submitted):
            raise ValueError('Duplicate candidate identifier')
        return candidates
    candidates = {}
    for name, acceleration, onset, lateral in controls:
        if acceleration is None:
            state_times = (np.array([t.time_us for t in scenario.time_points]) - times[0]) / 1e6
            poses = np.column_stack([np.interp(times_s, state_times, logged[:, 0]),
                                     np.interp(times_s, state_times, logged[:, 1]),
                                     np.interp(times_s, state_times, np.unwrap(logged[:, 2]))])
            speed = np.interp(times_s, state_times, [state.dynamic_car_state.speed for state in scenario.ego_states])
            ext = np.maximum(times_s - state_times[-1], 0)
            poses[:, :2] += (ext * speed)[:, None] * [np.cos(poses[-1, 2]), np.sin(poses[-1, 2])]
        else:
            distance, speed = timed_profile(times_s, init.dynamic_car_state.speed, acceleration, onset)
            poses = poses_at_distance(logged, distance)
            phase = np.clip(times_s / 2.3, 0, 1)
            offset = lateral * phase**2 * (3 - 2 * phase)
            poses[:, 0] -= offset * np.sin(poses[:, 2])
            poses[:, 1] += offset * np.cos(poses[:, 2])
            poses[:, 2] += np.arctan2(lateral * (6 * phase - 6 * phase**2) / 2.3, np.maximum(speed, 2))
        candidates[name] = build_reference(scenario, times, poses, speed)
    return candidates


def native_proposals(scenario, seconds, names):
    if not names:
        return {}, {}
    initialization = PlannerInitialization(scenario.get_route_roadblock_ids(), scenario.get_mission_goal(), scenario.map_api)
    state = scenario.ego_states[0]
    inputs = PlannerInput(iteration=SimulationIteration(scenario.time_points[0], 0),
                          history=SimpleNamespace(current_state=(state, scenario.detections[0])),
                          traffic_light_data=list(scenario.signals[0]))
    factories = {
        'nuplan_simple': lambda: SimplePlanner(10.0, .25, np.array([0.0, 0.0]), 5.0, 0.0),
        'nuplan_log_future': lambda: LogFuturePlanner(scenario, round((seconds + 1.0) / .1), seconds + 1.0),
        'nuplan_idm_initial': lambda: IDMPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, .5, 40.0),
    }
    plans, errors = {}, {}
    for name in names:
        try:
            planner = factories[name]()
            planner.initialize(initialization)
            plan = planner.compute_planner_trajectory(inputs)
            if plan.end_time < scenario.time_points[-1]:
                raise ValueError('The native proposal did not span the evaluation window')
            plans[name] = plan
        except (AssertionError, AttributeError, KeyError, ValueError, RuntimeError) as exc:
            errors[name] = f'{type(exc).__name__}: {exc}'
    return plans, errors


def tracking_controller(scenario):
    tracker = LQRTracker(np.array([10.]), np.array([1.]), np.array([1., 10., 0.]), np.array([1.]),
                         0.1, 10, 1e-4, 1e-2, 0.5, 0.2, VEHICLE)
    return TwoStageController(scenario, tracker, KinematicBicycleModel(VEHICLE))


class ReplayWithLeader(TracksObservation):
    def __init__(self, scenario, leader, lead):
        super().__init__(scenario)
        self.leader, self.lead = leader, lead

    def get_observation(self):
        actors = [obj for obj in super().get_observation().tracked_objects if obj.track_token != self.leader]
        return DetectionsTracks(TrackedObjects([*actors, self.lead[self.current_iteration]]))


class CollisionDependencyAuditMap(STRTreeOccupancyMap):
    """Observe the exact occupancy lookups made by the native IDM kernel."""

    def __init__(self, geom_map, audit):
        super().__init__(geom_map)
        self.audit = audit
        self.index = 0

    def intersects(self, geometry):
        candidates = super().intersects(geometry)
        members = dict(zip(candidates.get_all_ids(), candidates.get_all_geometries()))
        event = {'index': self.index, 'query': geometry, 'members': members, 'nearest': None}
        self.audit.append(event)
        return AuditedNearestMap(members, event)


class AuditedNearestMap(STRTreeOccupancyMap):
    def __init__(self, geometries, event):
        super().__init__(geometries)
        self.event = event

    def get_nearest_entry_to(self, geometry_id):
        closest, polygon, distance = super().get_nearest_entry_to(geometry_id)
        self.event['nearest'] = (geometry_id, closest, distance)
        return closest, polygon, distance


def same_reactive_geometry(audit, foreground, source, alternative):
    """Certify a paired rollout from one full native dependency trace.

    Current state, ego tracking, map, signals and the IDM update order agree at
    the start. Keep the induction only if every native closest-object choice
    (or empty-lead case) is unchanged. Refuse ties and a changed active leader.
    """
    eps = 1e-8
    changed = {i: target.box.geometry for i, (base, target) in enumerate(zip(source, alternative))
               if not base.box.geometry.equals_exact(target.box.geometry, 0.0)}
    statuses = Counter()
    for event in audit:
        polygon = changed.get(event['index'])
        if polygon is None:
            continue
        present = polygon.intersects(event['query'])
        if event['nearest'] is None:
            if present:
                return False, 'new_foreground_in_empty_lead_query', dict(statuses)
            statuses['same_empty'] += 1
            continue
        actor, closest, distance = event['nearest']
        if closest == foreground:
            return False, 'changed_foreground_was_active_lead', dict(statuses)
        self_box = event['members'][actor]
        if present and self_box.distance(polygon) <= distance + eps:
            return False, 'foreground_can_change_nearest', dict(statuses)
        if any(self_box.distance(poly) <= distance + eps for key, poly in event['members'].items()
               if key not in (actor, closest, foreground)):
            # STRtree can choose any of multiple index-dependent nearest objects.
            return False, 'background_nearest_tie', dict(statuses)
        statuses['same_unique_lead'] += 1
    return True, 'all_native_lead_queries_unchanged', dict(statuses)


class ReactiveWithLeader(IDMAgents):
    """Official reactive background, with one scripted actor as an open-loop obstacle."""

    def __init__(self, scenario, leader, lead, initial_manager=None, dependency_audit=None):
        super().__init__(10.0, 1.0, 1.5, 1.0, 2.0, OPEN_TYPES, scenario)
        self.leader, self.lead = leader, lead
        self.initial_manager = initial_manager
        self.dependency_audit = dependency_audit

    def _get_idm_agent_manager(self):
        rebuild = self._idm_agent_manager is None
        if rebuild and self.initial_manager is not None:
            initial_agents = {}
            for token, source_agent in self.initial_manager.agents.items():
                agent = copy(source_agent)
                agent._state = copy(source_agent._state)
                agent._policy = copy(source_agent._policy)
                agent._route = copy(source_agent._route)
                initial_agents[token] = agent
            geometry = dict(zip(self.initial_manager.agent_occupancy.get_all_ids(),
                                self.initial_manager.agent_occupancy.get_all_geometries()))
            occupancy = (CollisionDependencyAuditMap(geometry, self.dependency_audit) if self.dependency_audit is not None
                         else STRTreeOccupancyMap(geometry))
            self._idm_agent_manager = IDMAgentManager(initial_agents, occupancy, self._scenario.map_api)
            return self._idm_agent_manager
        manager = super()._get_idm_agent_manager()
        if rebuild:
            manager.agents.pop(self.leader, None)
            if manager.agent_occupancy.contains(self.leader):
                manager.agent_occupancy.remove([self.leader])
        return manager

    def _get_open_loop_track_objects(self, iteration):
        return [*super()._get_open_loop_track_objects(iteration), self.lead[iteration]]

    def update_observation(self, iteration, next_iteration, history):
        if self.dependency_audit is not None:
            self._get_idm_agent_manager().agent_occupancy.index = next_iteration.index
        super().update_observation(iteration, next_iteration, history)


class CachedEgoController(AbstractEgoController):
    """Cached exact states of the official LQR/bicycle rollout for a fixed action."""

    def __init__(self, states):
        self.states, self.index = states, 0

    def get_state(self):
        return self.states[self.index]

    def reset(self):
        self.index = 0

    def update_state(self, current_iteration, next_iteration, ego_state, trajectory):
        self.index = next_iteration.index


class InclusiveWindowStepper(StepSimulationTimeController):
    """The native controller reserves one index as a stop sentinel."""

    def number_of_iterations(self):
        return self.scenario.expected_steps + 1


def replay_ego(scenario, trajectory):
    controller = tracking_controller(scenario)
    iterations = [SimulationIteration(time, i) for i, time in enumerate(scenario.time_points)]
    states = [controller.get_state()]
    for a, b in zip(iterations, iterations[1:]):
        controller.update_state(a, b, states[-1], trajectory)
        states.append(controller.get_state())
    return states


def rollout(scenario, controller, observation, trajectory_or_policy, planner_initialize=None):
    sim = Simulation(SimulationSetup(InclusiveWindowStepper(scenario), observation, controller, scenario),
                     simulation_history_buffer_duration=2.0)
    initial = sim.initialize()
    if planner_initialize:
        planner_initialize(initial)
    while sim.is_simulation_running():
        if callable(trajectory_or_policy):
            trajectory = trajectory_or_policy(sim.get_planner_input())
        else:
            trajectory = trajectory_or_policy
        sim.propagate(trajectory)
    assert len(sim.history) == scenario.expected_steps
    assert sim.history.last().ego_state.time_point == scenario.time_points[-1]
    return sim.history


def route_metrics(scenario, states):
    history = SimulationHistory(scenario.map_api, scenario.get_mission_goal(), [SimpleNamespace(ego_state=s) for s in states])
    lane = EgoLaneChangeStatistics('ego_lane_change', 'Planning', 0.3)
    lane.compute(history, scenario)
    drivable = DrivableAreaComplianceStatistics('drivable_area_compliance', 'Planning', lane, 0.3)
    is_drivable = bool(drivable.compute(history, scenario)[0].statistics[0].value)
    progress = EgoProgressAlongExpertRouteStatistics('ego_progress_along_expert_route', 'Planning', 2)
    progress_ratio = float(progress.compute(history, scenario)[0].statistics[-1].value)
    corners = drivable.results[1].time_series.values
    return {'drivable': is_drivable, 'progress_ratio': progress_ratio, 'progress': progress_ratio >= 0.2,
            'all_corners_on_road': [bool(val) for val in corners]}


def vector_contacts(egos, actors, foreground, *, exact_devkit=False):
    """Equivalent contact test from already-known geometry with optional native loop."""
    hits = {'front': [], 'static': [], 'other_dynamic': []}
    for t, (ego, others) in enumerate(zip(egos, actors)):
        if exact_devkit:
            colliding = [x for x in others if in_collision(ego.car_footprint, x.box)]
        else:
            ego_radius = .5 * math.hypot(ego.car_footprint.length, ego.car_footprint.width)
            near = [obj for obj in others if ego.center.distance_to(obj.center) <
                    ego_radius + .5 * math.hypot(obj.box.length, obj.box.width)]
            colliding = [obj for obj, intersects in zip(near, shapely.intersects(
                ego.car_footprint.geometry, [obj.box.geometry for obj in near])) if intersects]
        for obj in colliding:
            cat = 'front' if obj.track_token == foreground else (
                'static' if obj.tracked_object_type in STATIC_OBJECT_TYPES else 'other_dynamic')
            hits[cat].append([t, obj.track_token])
    return hits


def history_geometry(history):
    return [{obj.track_token: (obj.center.x, obj.center.y, obj.center.heading, obj.box.length, obj.box.width)
             for obj in step.observation.tracked_objects} for step in history.data]


def label(hits, route):
    return int(route['drivable'] and route['progress'] and not any(hits.values()))


def comparable_pose(ego):
    return [ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading,
            ego.dynamic_car_state.rear_axle_velocity_2d.x, ego.dynamic_car_state.rear_axle_velocity_2d.y]


def compare_traffic(ref, altered, leader, reactive_tokens):
    biggest, first, moved, missing = {}, {}, set(), set()
    for i, (a, b) in enumerate(zip(ref, altered)):
        state_a = {track.track_token: track for track in a.observation.tracked_objects}
        state_b = {track.track_token: track for track in b.observation.tracked_objects}
        missing.update(((state_a.keys() ^ state_b.keys()) & reactive_tokens) - {leader})
        for token in state_a.keys() & state_b.keys() & reactive_tokens:
            if token == leader:
                continue
            x, y = state_a[token].center, state_b[token].center
            delta = math.hypot(x.x - y.x, x.y - y.y)
            if delta > .01:
                moved.add(token)
                first.setdefault(token, i)
                biggest[token] = max(biggest.get(token, 0.0), delta)
    return {'changed_idm_tokens': sorted(moved), 'first_changed_index_by_id': first,
            'max_displacement_m_by_id': biggest, 'presence_changed': sorted(missing)}


def reachable_all_clear(scenario, states, agents, leader):
    """Conservatively exclude collision with all initial reactive actors.

    Native IDM bounds forward acceleration at 1 m/s², never adds agents, and
    updates arc length using the current speed. We only use that arc bound when
    the agent cannot reach the distance at which v1.2 may rebuild its path.
    Path rebuild can re-anchor at the previous sample near the old path end.
    """
    steps_s = (np.array([t.time_us for t in scenario.time_points]) - scenario.time_points[0].time_us) / 1e6
    initial = [agent for token, agent in agents.items() if token != leader]
    for agent in initial:
        horizon = steps_s[-1]
        path_remodel_distance = agent._minimum_path_length + agent._policy.target_velocity * agent._policy.headway_time
        if agent.get_progress_to_go() <= path_remodel_distance + agent.velocity * horizon + .5 * horizon**2:
            # There is no admissible world-independent distance bound here.
            return False
        pose = agent.to_se2()
        radius = .5 * math.hypot(agent.width, agent.length)
        for ego, step in zip(states, steps_s):
            ego_radius = .5 * math.hypot(ego.car_footprint.width, ego.car_footprint.length)
            upper = agent.velocity * step + .5 * step**2 + radius + ego_radius
            if math.hypot(ego.center.x - pose.x, ego.center.y - pose.y) <= upper + 1e-6:
                return False
    return True


def encode_trace(history, hits, route, lead, affected):
    keep_ids = {lead, *affected, *(token for rows in hits.values() for _, token in rows)}
    return {'hits': hits, 'route': route, 'frames': [
        {'time_us': step.iteration.time_us, 'ego': comparable_pose(step.ego_state),
         'actors': {actor.track_token: [actor.center.x, actor.center.y, actor.center.heading, actor.box.length, actor.box.width]
                    for actor in step.observation.tracked_objects if actor.track_token in keep_ids}}
        for step in history.data
    ]}


def solve_case(job):
    record, seconds, world_names, action_names, submitted, modes, traces, parity, replan, causal = job
    started = perf_counter()
    scenario = Window(record, seconds)
    world_specs = [world for world in WORLDS if world[0] in world_names]
    leads = lead_worlds(scenario, record, world_specs)
    plans = references(scenario, seconds, [ctrl for ctrl in CONTROLS if ctrl[0] in action_names], submitted)
    proposals, proposal_errors = native_proposals(scenario, seconds, [name for name in UPSTREAM_ACTIONS if name in action_names]
                                                  if submitted is None else [])
    plans.update(proposals)
    leader = record['leader']
    if 'reactive' in modes:
        base_manager = ReactiveWithLeader(scenario, leader, next(iter(leads.values())))._get_idm_agent_manager()
    else:
        base_manager = None
    init_s = perf_counter() - started
    rows, effects, serial, timing = [], [], {}, Counter()
    for action_index, (action, trajectory) in enumerate(plans.items()):
        stage = perf_counter()
        ego_states = replay_ego(scenario, trajectory)
        timing['lqr_once_s'] += perf_counter() - stage
        stage = perf_counter()
        route = route_metrics(scenario, ego_states)
        timing['route_once_s'] += perf_counter() - stage
        stage = perf_counter()
        clear_envelope = reachable_all_clear(scenario, ego_states, base_manager.agents, leader) if base_manager else None
        timing['envelope_s'] += perf_counter() - stage
        for mode in modes:
            base_rollout = None
            base_row = None
            causal_anchor = None
            for world, scripted in leads.items():
                stage = perf_counter()
                if mode == 'reactive':
                    public = [[obj for obj in frame.tracked_objects if obj.tracked_object_type.name in OPEN_TYPES] + [lead]
                              for frame, lead in zip(scenario.detections, scripted)]
                else:
                    public = [[obj for obj in frame.tracked_objects if obj.track_token != leader] + [lead]
                              for frame, lead in zip(scenario.detections, scripted)]
                visible_hits = vector_contacts(ego_states, public, leader)
                decided_fail = label(visible_hits, route) == 0
                geometry_bit = 0 if decided_fail else (1 if mode == 'log_replay' or clear_envelope else None)
                geometry_s = perf_counter() - stage
                audit = [] if causal and mode == 'reactive' and geometry_bit is None and causal_anchor is None else None
                factory = ReactiveWithLeader if mode == 'reactive' else ReplayWithLeader
                run_native = parity == 'all' or (parity == 'first' and action_index == 0)
                if run_native:
                    stage = perf_counter()
                    official = rollout(scenario, tracking_controller(scenario), factory(scenario, leader, scripted), trajectory)
                    native_s = perf_counter() - stage
                stage = perf_counter()
                cached_observation = (ReactiveWithLeader(scenario, leader, scripted, base_manager, audit) if mode == 'reactive'
                                      else ReplayWithLeader(scenario, leader, scripted))
                production = rollout(scenario, CachedEgoController(ego_states), cached_observation, trajectory)
                shared_runtime = perf_counter() - stage
                stage = perf_counter()
                replay_hits = vector_contacts(ego_states, [list(s.observation.tracked_objects) for s in production.data], leader)
                replay_post_s = perf_counter() - stage
                if run_native:
                    actual_egos = official.extract_ego_state
                    stage = perf_counter()
                    native_hits = vector_contacts(actual_egos, [list(s.observation.tracked_objects) for s in official.data],
                                                  leader, exact_devkit=True)
                    native_route = route_metrics(scenario, actual_egos)
                    native_score_s = perf_counter() - stage
                    world_egos_same = np.array_equal([comparable_pose(s) for s in actual_egos],
                                                    [comparable_pose(s) for s in ego_states])
                    assert world_egos_same and native_route == route and native_hits == replay_hits, (
                        record['token'], action, world, mode, world_egos_same, native_route == route,
                        native_hits == replay_hits, native_hits, replay_hits,
                        float(np.max(np.abs(np.asarray([comparable_pose(s) for s in actual_egos]) -
                                            np.asarray([comparable_pose(s) for s in ego_states])))))
                    assert history_geometry(official) == history_geometry(production), ('cached IDM trajectory mismatch', action, world)
                else:
                    official = production
                    native_hits, native_route = replay_hits, route
                    native_s = native_score_s = world_egos_same = None
                truth = label(native_hits, native_route)
                assert geometry_bit is None or truth == geometry_bit
                row = dict(action=action, world=world, mode=mode, bit=truth, geometry_bit=geometry_bit,
                           prefix_control_fixed=True, tracking_matches_cached=world_egos_same,
                           native_hits=native_hits, known_hits=visible_hits, route=route,
                           residual_dynamic=sorted([tuple(item) for item in set(map(tuple, native_hits['other_dynamic'])) -
                                                    set(map(tuple, visible_hits['other_dynamic']))]),
                           native_s=native_s, native_score_s=native_score_s, cached_ego_idm_or_replay_s=shared_runtime,
                           full_trace_geometry_s=replay_post_s, known_geometry_s=geometry_s)
                if audit is not None:
                    causal_anchor = (row, audit, scripted, official)
                    row['causal_guard'] = {'status': 'anchor', 'native_lookups': len(audit)}
                elif geometry_bit is None and causal_anchor is not None:
                    anchor, source_audit, source_lead, source_history = causal_anchor
                    stage = perf_counter()
                    proved, status, lookups = same_reactive_geometry(source_audit, leader, source_lead, scripted)
                    guard_s = perf_counter() - stage
                    row['causal_guard'] = {'status': status, 'certified': proved, 'source': anchor['world'],
                                           'seconds': guard_s, 'lookups': lookups}
                    if proved:
                        assert truth == anchor['bit'], ('causal inference parity error', action, world)
                        for a, b in zip(history_geometry(source_history), history_geometry(official)):
                            a.pop(leader, None)
                            b.pop(leader, None)
                            assert a == b, ('full-state causal parity error', action, world)
                rows.append(row)
                if base_rollout is None:
                    base_rollout, base_row = official, row
                if mode == 'reactive':
                    effect = compare_traffic(base_rollout.data, official.data, leader, set(base_manager.agents))
                    effect.update(action=action, world=world, baseline=base_row['world'],
                                  background_bit_changed=bool(row['residual_dynamic']) != bool(base_row['residual_dynamic']),
                                  static_changed=native_hits['static'] != base_row['native_hits']['static'],
                                  any_other_dynamic_changed=native_hits['other_dynamic'] != base_row['native_hits']['other_dynamic'],
                                  front_contact_changed=bool(native_hits['front']) != bool(base_row['native_hits']['front']),
                                  front_clear_in_both=not native_hits['front'] and not base_row['native_hits']['front'],
                                  overall_bit_changed=truth != base_row['bit'])
                    effects.append(effect)
                    if traces:
                        serial[f'{action}:{world}'] = encode_trace(official, native_hits, route, leader,
                                                                  [*effect['changed_idm_tokens'], *effect['presence_changed'],
                                                                   *record['same_lane_rear']])
            if traces and mode == 'reactive' and base_rollout is not None:
                affected = {token for effect in effects if effect['action'] == action
                            for token in [*effect['changed_idm_tokens'], *effect['presence_changed']]}
                serial[f'{action}:{base_row["world"]}'] = encode_trace(base_rollout, base_row['native_hits'], route,
                                                                        leader, affected | set(record['same_lane_rear']))
    adaptive = run_replanning(scenario, record, leads, base_manager, serial if traces else None) if replan else None
    return {'scenario': record, 'init_s': init_s, 'shared_s': dict(timing), 'rows': rows, 'effects': effects,
            'replanning_diagnostic': adaptive, 'proposal_errors': proposal_errors, 'traces': serial}


def run_replanning(scenario, record, leads, base_manager, traces):
    """Compare worlds under nuPlan’s observation-dependent built-in IDM planner."""
    rows = []
    baseline = None
    for world, scripted in leads.items():
        planner = IDMPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, 40.0)
        try:
            stage = perf_counter()
            history = rollout(scenario, tracking_controller(scenario),
                              ReactiveWithLeader(scenario, record['leader'], scripted, base_manager),
                              planner.compute_planner_trajectory, planner.initialize)
            elapsed_s = perf_counter() - stage
            states = history.extract_ego_state
            route = route_metrics(scenario, states)
            hits = vector_contacts(states, [list(s.observation.tracked_objects) for s in history.data], record['leader'])
            if baseline is None:
                baseline = (world, states)
            maximum = max(math.hypot(a.rear_axle.x - b.rear_axle.x, a.rear_axle.y - b.rear_axle.y)
                          for a, b in zip(baseline[1], states))
            if traces is not None:
                traces[f'adaptive_idm:{world}'] = encode_trace(history, hits, route, record['leader'], record['same_lane_rear'])
            rows.append(dict(world=world, baseline_world=baseline[0], ego_delta_m=maximum, bit=label(hits, route),
                             route=route, hits=hits, runtime_s=elapsed_s))
        except (AssertionError, AttributeError, KeyError, ValueError, RuntimeError) as exc:
            rows.append(dict(world=world, error=f'{type(exc).__name__}: {exc}'))
    return rows


def solve_safe(job):
    try:
        return solve_case(job)
    except Exception:
        import traceback
        return {'scenario': job[0], 'error': traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=6.0)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--only-token')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--modes', nargs='+', choices=['log_replay', 'reactive'], default=['log_replay', 'reactive'])
    ap.add_argument('--worlds', nargs='+', choices=[world[0] for world in WORLDS], default=[world[0] for world in WORLDS])
    ap.add_argument('--actions', nargs='+', choices=[ctrl[0] for ctrl in CONTROLS] + list(UPSTREAM_ACTIONS),
                    default=[ctrl[0] for ctrl in CONTROLS])
    ap.add_argument('--submitted', type=Path, help='JSONL, one record {token, actions} per window')
    ap.add_argument('--parity', choices=['none', 'first', 'all'], default='all')
    ap.add_argument('--replan', action='store_true', help='Separate built-in observation-dependent IDM planner diagnostic')
    ap.add_argument('--causal', action='store_true', help='Check sharing using a full native dependency trace')
    ap.add_argument('--traces', action='store_true')
    args = ap.parse_args()
    if args.workers < 1 or not 0 <= args.shard < args.shards:
        ap.error('Workers must be positive, and shard must be in [0, shards)')
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if args.submitted:
        submitted_bytes = args.submitted.read_bytes()
        rows = [json.loads(line) for line in submitted_bytes.splitlines() if line]
        actions = {row['token']: row['actions'] for row in rows}
    else:
        actions = None
        submitted_bytes = None
    scenarios = [s for s in manifest['scenarios'] if ((not args.only_token or s['token'] == args.only_token) and
                  (not args.submitted or s['token'] in actions))][:args.limit]
    if not scenarios:
        ap.error('The requested scenario/action set is empty')
    scenarios = scenarios[args.shard::args.shards]
    args.output.mkdir(parents=True, exist_ok=True)
    run = {
        'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'candidate_sha256': hashlib.sha256(submitted_bytes).hexdigest() if submitted_bytes else None,
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'seconds': args.seconds, 'worlds': args.worlds, 'actions': args.actions, 'modes': args.modes,
        'parity': args.parity, 'replan': args.replan, 'traces': args.traces, 'causal': args.causal,
    }
    if args.resume:
        pending = []
        for record in scenarios:
            receipt = args.output / f'{record["token"]}.json'
            if not receipt.exists():
                pending.append(record)
                continue
            existing = json.loads(receipt.read_text())
            if existing['run'] != run or 'error' in existing:
                ap.error(f'Previous attempt differs or contains an error, see {receipt}')
        scenarios = pending
    jobs = [(record, args.seconds, args.worlds, args.actions, actions.get(record['token']) if actions else None,
             args.modes, args.traces, args.parity, args.replan, args.causal) for record in scenarios]
    failed = 0

    def write_result(result):
        nonlocal failed
        token = result['scenario']['token']
        traces = result.pop('traces', None)
        if traces:
            write_atomic(args.output / f'{token}.trace.json.gz', traces, compressed=True)
        result['run'] = run
        write_atomic(args.output / f'{token}.json', result)
        failed += int('error' in result)
        print(token, result.get('error', f"{len(result.get('rows', []))} query results"), flush=True)

    if args.workers == 1:
        for job in jobs:
            write_result(solve_safe(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(solve_safe, job) for job in jobs]
            for future in as_completed(futures):
                write_result(future.result())
    if failed:
        raise SystemExit(2)


def write_atomic(path, payload, *, compressed=False):
    fd = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False)
    temporary = Path(fd.name)
    fd.close()
    try:
        with (gzip.open(temporary, 'wt') if compressed else temporary.open('w')) as out:
            json.dump(payload, out, indent=None if compressed else 2, allow_nan=False)
            out.write('\n')
        if compressed:
            temporary.replace(path)
        else:
            path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
