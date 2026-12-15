"""Recover a single roadblock only when the recorded ego path identifies it."""

import numpy as np
import shapely


def straight_roadblock(scene):
    poses = scene.original(np.arange(17) * .4)
    xy = scene.world_xy(poses[:, :2])
    yaw = np.unwrap(poses[:, 2] + scene.yaw)
    if np.ptp(yaw) > .45 or np.linalg.norm(xy[-1] - xy[0]) < 12.:
        return None
    points = shapely.points(xy)
    direction = np.column_stack((np.cos(yaw), np.sin(yaw)))
    road = scene.road
    matches = [set() for _ in points]
    for index, lane_index in zip(*road.lane_tree.query(points, predicate='intersects'), strict=True):
        lane = road.lane_rows[lane_index]
        along = lane.center.project(points[index])
        if (lane.center.distance(points[index]) <= 1.4 and
                road.direction(lane.center, along) @ direction[index] >= .93):
            matches[index].add(lane.group)
    # Requiring each pose to identify the same block avoids choosing a route
    # across an intersection or between overlapping map alternatives.
    if len(matches[0]) != 1 or any(groups != matches[0] for groups in matches[1:]):
        return None
    return next(iter(matches[0]))
