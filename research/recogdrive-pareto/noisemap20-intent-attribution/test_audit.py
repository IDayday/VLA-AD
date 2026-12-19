"""Small deterministic fixtures, no NAVSIM data."""
import unittest
import numpy as np

import audit


class Checks(unittest.TestCase):
    def test_key_reversal(self):
        v = np.array([[[[0., .4], [.6, .8]], [[.6, .8], [0., .4]]]])
        x = audit.four(v, np.array([0]))
        np.testing.assert_allclose(x["native"], [[.2, .7]])
        np.testing.assert_allclose(x["other_key"], [[.2, .2]])
        np.testing.assert_allclose(x["best_request_mean"], [[.7, .7]])
        np.testing.assert_allclose(x["request_avg"] + x["draw_avg"], [[.6, .1]])

    def test_delivered(self):
        # A missed request with perfect progress must not raise the within-hit ceiling.
        shape = (3, 2, 8, 4)
        y = np.broadcast_to(np.arange(8)[None, None, :, None], shape).copy()
        f = np.ones(shape, dtype=bool)
        s = np.ones(shape + (7,))
        s[..., 3] = [0, .6, 1, 1]
        y[:, :, 0, 2] = 3
        f[..., 3] = False
        s[..., 3, 1] = 0
        s[..., 0] = f*(7+5*s[..., 3])/12
        ans = audit.pool_report(s, f, y, np.zeros(3, int), np.array([0, 0, 1]))
        self.assertAlmostEqual(ans["delivered"]["same_delivered_EP_room"][0], 6.25)
        self.assertAlmostEqual(ans["delivered"]["pass_hit"][0], 50.)
        self.assertAlmostEqual(ans["matched_90"]["native"][0], 0.)
        self.assertAlmostEqual(ans["R"]["native_best_draw"][0], 100.)
        self.assertAlmostEqual(ans["matched_R"]["native_best_draw"][0], 1000/12)
        with self.assertRaises(AssertionError):
            audit.validate(s, ~f, y)

    def test_log_weight_and_cell_transfer(self):
        logs = np.array([0, 0, 1])
        s = np.array([[.6, .6], [.6, .6], [.8, .8]])
        f = np.ones_like(s, dtype=bool)
        h = f.copy()
        h[-1] = False
        a = audit.paired((s, f, f), (s, f, h), logs)
        self.assertAlmostEqual(a["hit_10_mass"][0], 50)
        self.assertAlmostEqual(a["delta_hit_S"][0], -40)
        self.assertAlmostEqual(a["delta_miss_S"][0], 40)
        self.assertAlmostEqual(a["hit_10_delta_S"][0], 0)
        self.assertAlmostEqual(a["delta_S"][0], 0)

    def test_empty_pool(self):
        s = np.zeros((2, 2, 8, 16, 7))
        f = np.zeros(s.shape[:-1], dtype=bool)
        a = audit.pool_report(s, f, f.astype(int), np.array([1, 3]), np.array([0, 1]))
        self.assertAlmostEqual(a["delivered"]["no_delivery"][0], 100)
        self.assertAlmostEqual(a["matched_R"]["request_avg"][0], 0)
        self.assertAlmostEqual(a["R"]["draw_avg"][0], 0)


if __name__ == "__main__":
    unittest.main()
