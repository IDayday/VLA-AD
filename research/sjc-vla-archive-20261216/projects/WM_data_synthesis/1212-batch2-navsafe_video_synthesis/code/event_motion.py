"""Sample object tracks in the ego-aligned nuPlan world frame."""

import numpy as np

from geometry import actor_pose as batch1_pose


def actor_pose(spec, times):
    if spec['motion'] != 'waypoints':
        return batch1_pose(spec, times)
    knots = np.asarray(spec['waypoints'], dtype=float)
    times = np.asarray(times, dtype=float)
    return np.column_stack([np.interp(times, knots[:, 0], col)
                            for col in (knots[:, 1], knots[:, 2], np.unwrap(knots[:, 3]))])


def shows_approach(category, actors):
    if category!='C-2':
        return True
    endpoints=actor_pose(actors[0],[-1.5,0.])[:,:2]
    return np.linalg.norm(endpoints[1]-endpoints[0])>=1.
