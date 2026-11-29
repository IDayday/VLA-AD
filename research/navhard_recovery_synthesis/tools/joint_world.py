"""Importable joint ego/IDM state and restoration of our legacy snapshots.

Transition physics and actor bookkeeping are unchanged from the component
probe. A module-qualified class makes new checkpoints load in fresh processes.
"""
import copy
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['NUPLAN_MAPS_ROOT'] = '/mnt/navsim/maps'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(ROOT / 'repos/navsim'))

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_state_to_state_array, state_array_to_ego_state)
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import filter_tracked_objects_by_type

def object_record(obj, origin):
    vel = obj.velocity.array if hasattr(obj, 'velocity') else np.zeros(2)
    assert np.isfinite(list(obj.center.serialize()) + list(vel) +
                       [obj.box.length, obj.box.width, obj.box.height]).all()
    return {'track_token': obj.track_token, 'kind': obj.tracked_object_type.name,
            'center_xy_heading': list(obj.center.serialize()), 'velocity_xy': vel.tolist(),
            'length_width_height': [obj.box.length, obj.box.width, obj.box.height],
            'source': origin}


def world_frame(ego, objects, step, simulated_ids):
    tokens = [o.track_token for o in objects]
    assert len(tokens) == len(set(tokens))
    assert np.isfinite(ego_state_to_state_array(ego)).all()
    return {'step': step, 'timestamp_us': ego.time_us,
            'ego_rear_axle_state': ego_state_to_state_array(ego).tolist(),
            'ego_center_xy_heading': list(ego.center.serialize()),
            'actors': [object_record(o, 'reactive_IDM' if o.track_token in simulated_ids else 'explicit_log_replay')
                       for o in sorted(objects, key=lambda x: x.track_token)]}


class JointWorld:
    def __init__(self, initial, logged, map_api, times, editable_ids, traffic_controls=None):
        self.initial = initial
        self.times = times
        self.logged = logged
        if traffic_controls is not None:
            assert len(traffic_controls) == len(times) == len(logged)
            for mapping in traffic_controls:
                assert set(mapping) == set(TrafficLightStatusType)
                assert all(isinstance(token, str) for values in mapping.values() for token in values)
        self.traffic_controls = traffic_controls
        cfg = OmegaConf.load(ROOT / 'repos/navsim/navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml')
        self.observer = instantiate(cfg.reactive.idm_agents_observation)
        self.vehicles = filter_tracked_objects_by_type([logged[0]], TrackedObjectType.VEHICLE)[0]
        self.vehicles = DetectionsTracks(TrackedObjects([o for o in self.vehicles.tracked_objects
                                                       if o.track_token in editable_ids]))
        self.manager = self.observer._get_idm_agent_manager(initial, self.vehicles, map_api)
        self.initial_ids = set(self.manager.agents)
        originals = {o.track_token: o for o in logged[0].tracked_objects}
        self.snap = []
        for token, agent in self.manager.agents.items():
            old, new = originals[token], agent.agent
            yaw = (new.center.heading-old.center.heading+np.pi) % (2*np.pi)-np.pi
            self.snap.append({'token': token, 'xy_m': float(np.linalg.norm(new.center.array[:2]-old.center.array[:2])),
                              'heading_rad': float(abs(yaw))})
        self.step = 0
        self.ego = initial

    def snapshot_objects(self, step):
        active = self.manager.get_active_agents(step, None, None).tracked_objects.tracked_objects
        ids = {o.track_token for o in active}
        # Replay all missing vehicles, non-vehicles and future entrants explicitly.
        replay = [o for o in self.logged[step].tracked_objects if o.track_token not in ids]
        objects = copy.deepcopy(active + replay)
        for obj in objects:
            meta = obj.metadata
            obj._metadata = SceneObjectMetadata(timestamp_us=self.times[step].time_us, token=meta.token,
                track_token=meta.track_token, track_id=meta.track_id, category_name=meta.category_name)
        assert set(o.track_token for o in self.logged[step].tracked_objects).issubset(o.track_token for o in objects)
        return objects, ids

    def advance(self, next_state):
        k = self.step + 1
        # Propagate traffic from t[k-1] to t[k], seeing the ego and obstacles at
        # t[k-1]. The converted ego rear axle is never treated as its box center.
        active_ids = set(self.manager.agents)
        obstacles = [o for o in self.logged[k-1].tracked_objects if o.track_token not in active_ids]
        # A non-None empty control map enables the native route extension. None
        # disables plan_route and makes cars stop at their first lane-segment end.
        # This probe may inspect rejected scenes, but can only qualify signal-free
        # paths; checks() records the actual ego and reactive-actor corridors.
        schedule = getattr(self, 'traffic_controls', None)
        controls = schedule[k] if schedule is not None else {status: [] for status in TrafficLightStatusType}
        self.manager.propagate_agents(self.ego, .1, k, obstacles, self.observer._radius, controls)
        self.ego = state_array_to_ego_state(next_state, self.times[k], self.initial.car_footprint.vehicle_parameters)
        self.step = k
        objects, ids = self.snapshot_objects(k)
        return world_frame(self.ego, objects, k, ids)


class _LegacyWorldUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # The original command-line probe produced this exact private class.
        # Map only that legacy name; original artifacts remain unchanged.
        if module == '__main__' and name == 'JointWorld':
            return JointWorld
        return super().find_class(module, name)


def load_world_checkpoint(path):
    with Path(path).open('rb') as stream:
        world = _LegacyWorldUnpickler(stream).load()
    assert isinstance(world, JointWorld)
    return world
