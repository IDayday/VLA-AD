"""Replay a nuPlan route-extension edge case for a speed-only reach envelope.

The lane objects are minimal fixtures. The path fitting, extension, IDM update,
and rectangle intersection all use the unmodified local nuPlan devkit.
"""

import json
import math
from collections import defaultdict
from types import SimpleNamespace

from nuplan.common.actor_state.oriented_box import OrientedBox, in_collision
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMLeadAgentState


def lane(name, centers, successors):
    baseline = SimpleNamespace(
        discrete_path=[StateSE2(float(x), 0.0, 0.0) for x in centers],
        get_curvature_at_arc_length=lambda _: 0.0,
    )
    return SimpleNamespace(
        id=name, baseline_path=baseline, speed_limit_mps=10.0,
        has_traffic_lights=lambda: False, outgoing_edges=successors,
    )


def check():
    successor = lane("next", range(3, 71), [])
    first = lane("start", range(4), [successor])
    initial = IDMInitialState(
        metadata=SceneObjectMetadata(0, "follow", 1, "follow"),
        tracked_object_type=TrackedObjectType.VEHICLE, box=OrientedBox(StateSE2(2.0, 0, 0), 4.5, 1.8, 1.5),
        velocity=StateVector2D(0, 0), path_progress=2.0, predictions=None,
    )
    agent = IDMAgent(0, initial, [first], IDMPolicy(10, 1, 1.5, 1, 2), minimum_path_length=20)
    ego = OrientedBox(StateSE2(-3.0, 0.0, 0.0), 4.5, 1.8, 1.5)
    before = agent.agent.box
    step = 0.1
    radius = 0.5 * math.hypot(4.5, 1.8)
    bound = 2 * radius + 0.5 * step**2
    agent.plan_route(defaultdict(list))
    agent.propagate(IDMLeadAgentState(100.0, 10.0, 0.0), step)
    after = agent.agent.box
    assert not in_collision(ego, before) and in_collision(ego, after)
    assert ego.center.distance_to(before.center) > bound
    return {
        "initial_x_m": before.center.x, "after_one_official_update_x_m": after.center.x,
        "dt_s": step, "initial_speed_mps": 0.0, "max_acceleration_mps2": 1.0,
        "initial_center_distance_m": ego.center.distance_to(before.center),
        "max_center_displacement_from_speed_m": 0.5 * step**2,
        "combined_circumscribed_radii_plus_speed_bound_m": bound,
        "contact_initial": in_collision(ego, before), "contact_after_step": in_collision(ego, after),
        "scope": "constructed straight lanes; one official IDMAgent extension and propagation",
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
