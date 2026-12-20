"""No private inputs or training required."""
import unittest

import numpy as np

from evidence import both_bounds, diff, marginals, compare
from prepare_slots import schedule
from replay256 import decompose


class Evidence(unittest.TestCase):
    def test_weighted_bounds(self):
        rng = np.random.default_rng(19)
        for j in range(300):
            n = 71
            f, h, p = (rng.random((2, n)) < rng.uniform(.1, 1),
                       rng.random((2, n)) < rng.uniform(.1, 1), rng.random((2, n)))
            w = f & h
            s = np.where(f, (7+5*p)/12, rng.random((2, n)))
            weights = rng.dirichlet(np.ones(n))
            def avg(x):
                return 100*(x @ weights)
            def raw(i):
                m = dict(PDMS=s[i], R=s[i]*f[i], F=f[i], feasible_hit=w[i],
                         pass90=f[i] & (s[i] >= .9))
                return dict(level={k: [avg(v)/100] for k, v in m.items()})
            src, dst = raw(0), raw(1)
            dst.update(gained_F=[avg(~f[0] & f[1])/100], lost_F=[avg(f[0] & ~f[1])/100])
            record = compare({"D0": src, "other": dst}, "D0", "other")
            lo, hi = record["new_W_S_contribution_bounds"]
            realized = avg(w[1]*(s[1]-s[0]))
            self.assertTrue(lo-1e-8 <= realized <= hi+1e-8)
            a, b = marginals(src), marginals(dst)
            change = avg(w[1]*p[1]-w[0]*p[0])
            bounds = diff(b["WP"], a["WP"])
            self.assertTrue(bounds[0]-1e-8 <= change <= bounds[1]+1e-8)
            actual = avg(w[0]*w[1]*(s[1]-s[0]))
            for pair in (bounds, [change, change]):
                lo, hi = both_bounds(pair, avg(~f[0] & f[1]), avg(f[0] & ~f[1]),
                                     a["U"], b["U"])
                self.assertTrue(lo-1e-8 <= actual <= hi+1e-8)

    def test_zero_gain_despite_mask_change(self):
        s = np.array([[.8, .9], [.75, .65]])
        f = np.ones_like(s, dtype=bool)
        row = decompose((s, f, f), (s, f, ~f), np.arange(2))
        self.assertEqual(row["new_pass_miss_gain"][0], 0.)
        self.assertLess(row["delta_hit_R"][0], -70)
        self.assertEqual(row["pass_hit_11_delta_S"][0], 0.)

    def test_realized_gain_is_partitioned(self):
        f = np.array([[True, False], [True, True]])
        h = np.array([[True, True], [False, True]])
        x = decompose((np.full((2, 2), .6), ~f, h), (np.full((2, 2), .8), f, h),
                      np.arange(2))
        self.assertAlmostEqual(x["new_pass_miss_gain"][0], 5)
        self.assertAlmostEqual(x["new_W_gain"][0], 10)
        self.assertAlmostEqual(x["new_fail_gain"][0], 5)
        self.assertAlmostEqual(x["delta_S"][0], 20)


class Slots(unittest.TestCase):
    def setUp(self):
        self.old = np.array([[0, 6], [0, 6], [0, 7], [2, 7], [2, 6]]*4, np.int32)
        self.source = np.array([0, 2])
        self.ptr = np.array([0, 4, 6, 9])
        self.label = np.array([1, 1, 0, 0, 4, 5, 3, 3, 3])
        self.score = np.ones((9, 7))
        self.score[:, 3] = [.1, .97, .1, .8, .1, .85, .4, .95, .98]
        self.score[:, 0] = (7+5*self.score[:, 3])/12
        self.score[4:6] = np.nan  # deliberately unusable validation row
        self.score[8, 1] = 0
        self.args = self.old, self.source, self.ptr, self.label, self.score

    def test_first_occurrence_and_stop_preserved(self):
        out, data = schedule(*self.args)
        self.assertGreater(data["eligible_repeat_low"], 0)
        self.assertEqual(out["G3b"][0, 0], 0)
        self.assertEqual(out["G3b"][1, 0], 1)
        for arm, v in out.items():
            self.assertTrue((v[self.old == 2] == 2).all())
            self.assertFalse((v == 8).any())
            np.testing.assert_array_equal(self.label[v], self.label[self.old])
            if arm.startswith("G3"):
                self.assertTrue(set(self.old.flat).issubset(set(v.flat)))
                self.assertEqual(data["arms"][arm]["lost_high80"], 0)
        self.assertEqual(data, schedule(*self.args)[1])

    def test_no_better_witness(self):
        self.score[[1, 7], 0] = .7
        self.score[[1, 7], 3] = .28
        out, data = schedule(*self.args)
        self.assertEqual(data["eligible_low"], 0)
        np.testing.assert_array_equal(self.old, out["G3b"])

    def test_cross_frame_rejected(self):
        self.old[0, 0] = 6
        with self.assertRaises(AssertionError):
            schedule(*self.args)


if __name__ == "__main__":
    unittest.main()
