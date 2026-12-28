"""Synthetic R36 checks. Run python -m unittest test_events36."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from events36 import METRIC_KEYS, pair_metrics, sat_margin, select_event


def track(x=0.):
    return np.tile([x, 0., 0., 4., 2.], (40, 1))


class Geometry(unittest.TestCase):
    def test_aligned_touch_overlap_corner_invalid(self):
        actors = track()[:7]
        actors[:, :2] = [[5, 0], [4, 0], [0, -1.9], [5, 3], [0, 0], [0, 0], [0, 0]]
        actors[5] = np.nan
        actors[6, 4] = 0
        m, n = sat_margin(track()[0], actors)
        assert_allclose(m, [1, 0, -.1, 1, -2, np.nan, np.nan])
        assert_allclose(n[:3], [[-1, 0], [-1, 0], [0, 1]])
        self.assertTrue(np.isnan(n[5:]).all())
        with self.assertRaises(ValueError):
            sat_margin([1, 2], actors)

    def test_actor_axis_rotation_and_normal(self):
        # Ego axes alone overlap. Actor's short axis separates the pair.
        e, a = track()[0], np.array([3.3, 1.4, -np.pi/4, 4, 2])
        m, n = sat_margin(e, a)
        assert_allclose(m, 1.7 / np.sqrt(2) - 1.)
        assert_allclose(n, [-1/np.sqrt(2)]*2)
        m2, n2 = sat_margin(a, e)
        assert_allclose([m2], [m])
        assert_allclose(n2, -n)

    def test_broadcast_increasing_clearance(self):
        rng = np.random.default_rng(36)
        e, a = track()[:, None, :], track()[None, :7, :]
        for x in (e, a):
            x[..., :3] += rng.normal(size=x[..., :3].shape)
        m, n = sat_margin(e, a)
        self.assertEqual(m.shape, (40, 7))
        assert_allclose(np.linalg.norm(n, axis=-1), 1)
        shifted = np.broadcast_to(e, (40, 7, 5)).copy()
        shifted[..., :2] += .01 * n
        assert_allclose(sat_margin(shifted, a)[0], m + .01, atol=1e-12)


class EventPair(unittest.TestCase):
    def setUp(self):
        self.pilot = track()
        self.actors = {"j": track(7.)}
        self.actors["j"][19, 0] = 4.
        self.event = select_event(self.pilot, self.actors)
        self.ego = np.stack([track(), track()])
        self.ego[:, 19, 0] = [.05, -.05]
        self.scores = np.array([[.8, .5, 1, 1, 1, 1, 1], [.9, 1, 1, .1, 1, 1, 1]])
        self.faults = [[("j", 19)], []]

    def read(self, **kwargs):
        return pair_metrics(self.event, self.actors, self.ego, self.scores, self.faults, **kwargs)

    def test_selection_and_frozen_window(self):
        self.assertEqual((self.event.index, self.event.start, self.event.stop, self.event.pre_stop),
                         (19, 17, 22, 10))
        self.actors["k"] = track(np.nan)
        self.actors["k"][23] = [3.85, 0, 0, 4, 2]
        self.actors["k"][25] = [3.75, 0, 0, 4, 2]
        new = select_event(self.pilot, self.actors, [("k", 25), ("k", 23)])
        self.assertEqual((new.actor_id, new.index), ("k", 23))
        # Both leaves overlap k later. The frozen j event must stay put.
        self.assertEqual(self.read()["strict05"], 1)

    def test_positive_invalid_fallback(self):
        a = self.actors["j"]
        a[19, 0] = 5.
        self.assertEqual(select_event(self.pilot, self.actors, []).index, 19)
        for x in (5.001, 3.49, np.nan):
            a[19, 0] = x
            self.assertIsNone(select_event(self.pilot, self.actors))
        self.assertIsNone(select_event(self.pilot, self.actors, [("missing", 19)]))
        a[9, 0] = 4.
        self.assertIsNone(select_event(self.pilot, self.actors))
        with self.assertRaises(ValueError):
            select_event(self.pilot, self.actors, [("j", -1)])

    def test_directed_and_symmetric(self):
        self.scores = self.scores.astype(np.float32)
        d = self.read()
        self.assertEqual(tuple(d), METRIC_KEYS)
        json.dumps(d, allow_nan=False)
        for k in ("geo05", "effective05", "strict05", "target_flip", "nc_flip", "pass1"):
            self.assertEqual(d[k], 1, k)
        self.assertEqual(d["pass0"], 0)
        self.assertAlmostEqual(d["margin_delta_m"], .1)
        self.assertAlmostEqual(d["projected_delta_m"], .1)
        self.scores, self.ego, self.faults = self.scores[::-1], self.ego[::-1], self.faults[::-1]
        self.assertEqual(self.read()["strict05"], 1)
        self.assertAlmostEqual(self.read()["projected_delta_m"], -.1)

    def test_other_actor_late_and_unknown(self):
        for hit, key in [(("k", 19), "other_fault"), (("j", 22), "late_target")]:
            self.faults = [[hit], []]
            d = self.read()
            self.assertEqual((d["effective05"], d["geo05"], d["nc_flip"], d[key]), (0, 1, 1, 1))
            self.assertEqual((d["event_fault_known"], d["geo05_same_target"]), (1, 1))
        self.faults = [None, []]
        d = self.read()
        self.assertEqual((d["fault_known"], d["local05"], d["geo_flip"]), (0, 0, 1))
        self.assertEqual((d["event_fault_known"], d["geo05_same_target"]), (0, 0))
        self.event = None
        d = self.read()
        self.assertEqual((d["event_known"], d["nc_flip"], d["effective05"]), (0, 1, 0))

    def test_window_fault_not_same_tick_geometry(self):
        self.ego[0, 19, 0] = -.02
        self.actors["j"][21, 0] = 4.
        self.ego[0, 21, 0] = .04
        self.faults = [[("j", 21)], []]
        d = self.read()
        self.assertEqual((d["local05"], d["effective05"], d["strict05"]), (1, 1, 0))
        self.assertEqual((d["time_s"], d["first_fault0_s"]), (2., 2.2))
        self.assertAlmostEqual(d["margin0_m"], .02)

    def test_persistent_contact_uses_first_target_tick(self):
        self.faults = [[("j", 22), ("j", 19), ("j", 16)], []]
        d = self.read()
        self.assertEqual((d["target0"], d["early_target"], d["late_target"]), (0, 1, 0))
        self.assertEqual((d["first_fault0_s"], d["effective05"]), (1.7, 0))
        # An earlier fault on a different actor is a separate measurement.
        self.faults = [[("j", 22), ("k", 9), ("j", 17)], []]
        d = self.read()
        self.assertEqual((d["target0"], d["early_target"], d["late_target"]), (1, 0, 0))
        self.assertEqual((d["first_fault0_s"], d["other_fault"]), (1., 1))

    def test_pre_window_and_post(self):
        self.ego[0, 22:, 0] = 8.
        self.ego[0, 9, 0] = .5
        self.ego[0, 9, 2] = 2*np.pi - .1
        speed = np.zeros((2, 40))
        speed[1, 17] = 3.
        d = self.read(speed=speed)
        self.assertAlmostEqual(d["pre_yaw_rad"], .1)
        self.assertEqual((d["post_max_m"], d["window_speed_mps"], d["effective05"]), (8., 3., 1))
        for i in (9, 17, 21):
            self.ego[0, i, 0] = .501
            self.assertEqual(self.read()["local05"], 0)
            self.ego[0, i, 0] = 0.

    def test_gates_and_bands(self):
        for col in (0, 1, 2, 4, 5, 6):
            self.scores[1, col] -= .01
            self.assertEqual(self.read()["effective05"], 0)
            self.scores[1, col] += .01
        self.scores[0, 0] = .801
        self.assertEqual(self.read()["effective05"], 0)
        self.scores[0, 0] = .8
        for x, expected in [(.1, (0, 1, 1)), (.2, (0, 0, 1)), (.201, (0, 0, 0))]:
            self.ego[0, 19, 0] = x
            d = self.read()
            self.assertEqual(tuple(d["strict" + b] for b in ("05", "10", "20")), expected)

    def test_end_clipping_and_missing_target(self):
        self.actors["j"][[19, 39], 0] = [7., 4.]
        self.event = select_event(self.pilot, self.actors)
        self.assertEqual((self.event.stop, self.read()["post_known"]), (40, 0))
        self.actors["j"][39] = np.nan
        with self.assertRaises(ValueError):
            self.read()


if __name__ == "__main__":
    unittest.main()
