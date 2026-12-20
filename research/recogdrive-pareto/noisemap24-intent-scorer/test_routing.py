import unittest

import numpy as np
from routing import summarize, COUNTS, Z


class FixedPoolTest(unittest.TestCase):
    def test_two_oracles_and_mask(self):
        q = -np.arange(16)[None].astype(float)
        v = -np.arange(8)[None].astype(float)
        y = np.zeros((1, 16, 9))
        y[..., 7] = 1.
        y[..., 8] = Z
        y[0, [0, 1, 2, 4, 5], 0] = [.3, .65, .89, .98, .99]
        y[0, 4, 8] = 7  # high score, failed request
        d = summarize(q, v, y)
        for key, expected in dict(S=.30, winners_oracle=.98, oracle_S=.99, local_loss=.01,
                                  global_loss=.68, winners_keep1=1, winners_lost_W90=1,
                                  v1_oracle=.65, v2_oracle=.89, v2_lost_W90=1,
                                  v3_lost_W90=0, v3_remaining_miss_W90=1).items():
            self.assertAlmostEqual(d[key][0], expected)
        self.assertEqual(d["request2_executed"][0], .5)
        self.assertAlmostEqual(d["request2_within"][0], .01)
        v[0, 2] = 1
        d = summarize(q, v, y)
        self.assertAlmostEqual(d["v1_delta"][0], .68)
        self.assertEqual(d["v1_W90"][0], 0)

    def test_identities_and_order(self):
        rng = np.random.default_rng(191)
        q = rng.normal(size=(70,16))
        v = rng.normal(size=(70,8))
        y = rng.uniform(size=(70,16,9))
        y[..., 7] = rng.integers(2, size=q.shape)
        y[..., 8] = Z
        d = summarize(q, v, y)
        self.assertTrue(all(arr.shape == (70,) for arr in d.values()))
        np.testing.assert_allclose(d["local_loss"]+d["global_loss"], d["regret"])
        self.assertTrue((d["local_loss"] >= 0).all() and (d["global_loss"] >= 0).all())
        last = np.zeros(70)
        for m in COUNTS:
            k = f"v{m}_"
            self.assertTrue((d[k+"oracle"] >= last).all())
            last = d[k+"oracle"]
            np.testing.assert_allclose(d[k+"prune_loss"]+d[k+"rerank_loss"],
                                       d["oracle_S"]-d[k+"S"], atol=1e-8)
            np.testing.assert_array_equal(d[k+"lost_W90"]+d[k+"remaining_miss_W90"]+
                                          d[k+"W90"], d["supply_W90"])
        np.testing.assert_array_equal(d["v8_delta"], 0.)
        idx = np.arange(16).reshape(-1, 2)[:, ::-1].ravel()
        other = summarize(q[:, idx], v, y[:, idx])
        for name in d:
            np.testing.assert_array_equal(other[name], d[name])

    def test_stable_ties_and_invalid(self):
        q, v, y = np.zeros((2,16)), np.zeros((2,8)), np.zeros((2,16,9))
        y[:, 1, 0] = 1.
        self.assertTrue((summarize(q, v, y)["local_loss"] == 1).all())
        with self.assertRaises(ValueError):
            summarize(q, v[:1], y)
        q[1, 5] = np.nan
        with self.assertRaises(ValueError):
            summarize(q, v, y)


if __name__ == "__main__":
    unittest.main()
