"""Synthetic tests only. No NAVSIM imports or experiment files."""
from types import SimpleNamespace as NS
import unittest
import numpy as np

from semantic import observe


def states():
    x = np.zeros((41, 11))
    x[:, 0] = np.arange(41)
    x[:, 3] = 10.
    return x


class Map:
    map_types = ["ROADBLOCK", "ROADBLOCK", "LANE", "LANE", "LANE_CONNECTOR"]
    tokens = ["r1", "r2", "a", "b", "ab"]

    def __init__(self, joint=False, split=False):
        self.joint, self.split = joint, split

    def points_in_polygons(self, xy):
        t = np.linspace(0, 1, len(xy))
        seg = t > .5 if self.split else t > 1.
        branch = ((t >= .4) & (t <= .6)) if self.joint else t > 1.
        side = seg if self.split else np.abs(xy[:, 1]) > 1.7
        return np.stack([~seg, seg, ~side & ~branch, side & ~branch, branch])


def scene(road, line):
    return NS(drivable_area_map=road, centerline=NS(linestring=NS(coords=line)),
              route_lane_ids=["a", "b"])


class TestSemantics(unittest.TestCase):
    def test_velocity_ignores_label_and_heading(self):
        x = states()
        x[:, 2] = 1.5  # original mean heading is far from cruise
        self.assertEqual(observe(NS(), x, None, 1)["success"], 1.)
        x[:, 3] += np.linspace(0., 3., len(x))
        self.assertEqual(observe(NS(), x, None, 2)["success"], 1.)
        self.assertEqual(observe(NS(), x, np.zeros(7), 3)["success"], 0.)
        x[:, 3] = x[::-1, 3].copy()
        self.assertEqual(observe(NS(), x, np.ones(7), 3)["success"], 1.)
        x[:, 3] = 1.
        self.assertEqual(observe(NS(), x, None, 0)["success"], 1.)
        x[:, 3] = 1.7
        self.assertEqual(observe(NS(), x, None, 0)["unknown"], 1.)

    def test_pose_only_and_missing_geometry(self):
        x = states()
        cache = NS(ego_state=NS(rear_axle=NS(x=0., y=0., heading=0.)))
        v = observe(cache, x[5::5, :3], None, 1)
        self.assertEqual((v["source_pose_speed"], v["success"]), (1., 1.))
        x[:, 2] = .65
        w = observe(cache, x, None, 5)
        self.assertEqual(v.keys(), w.keys())
        self.assertEqual((w["known"], w["success"], w["map_available"]), (0., 0., 0.))
        x[0, 3] = np.nan
        self.assertEqual(observe(cache, x, None, 0)["known"], 0.)

    def test_same_block_lane_change_and_segment_boundary(self):
        x = states()
        c = scene(Map(), [(0., 0.), (50., 0.)])
        self.assertEqual(observe(c, x, None, 4)["known"], 1.)
        self.assertEqual(observe(c, x, None, 4)["success"], 0.)
        x[:, 1] = np.linspace(0, 3.5, len(x))
        self.assertEqual(observe(c, x, None, 4)["success"], 1.)
        self.assertEqual(observe(c, x, None, 6)["success"], 0.)
        x[:, 1] *= -1
        self.assertEqual(observe(c, x, None, 6)["success"], 1.)
        c.drivable_area_map = Map(split=True)
        u = observe(c, x, None, 6)
        self.assertEqual((u["lane_id_changed"], u["known"]), (1., 0.))

    def test_turn_needs_map_and_route(self):
        x = states()
        x[:, 0] = np.minimum(np.arange(41), 20)
        x[:, 1] = np.maximum(np.arange(41) - 20, 0)
        c = scene(Map(joint=True, split=True), [(0, 0), (20, 0), (20, 20)])
        self.assertEqual(observe(c, x, None, 5)["success"], 1.)
        self.assertEqual(observe(c, x, None, 7)["success"], 0.)
        c.route_lane_ids = ["a"]
        self.assertEqual(observe(c, x, None, 5)["unknown"], 1.)

    def test_rule_margin_is_separate(self):
        x = states()
        # Change geometric step lengths by 0.25 m but hold state velocity constant.
        x[20:, 0] += np.linspace(0, 1, 21)
        d = observe(NS(), x, None, 1)
        self.assertEqual((d["near_trend"], d["near_request"], d["success"]), (1., 1., 1.))
        self.assertTrue(all(type(i) is float for i in d.values()))


if __name__ == "__main__":
    unittest.main()
