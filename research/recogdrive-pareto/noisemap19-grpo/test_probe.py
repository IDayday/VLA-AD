import itertools
import json
import unittest
from pathlib import Path

import numpy as np

import probe
import reanalyse


class TestProbe(unittest.TestCase):
    def test_group_coverage(self):
        pop = "sslllxxx"
        for k in range(1, len(pop)+1):
            exact = np.mean([("s" in c and "l" in c) for c in itertools.combinations(pop, k)])
            self.assertAlmostEqual(probe.comparison_chance(len(pop), 2, 3, k), exact)
        with self.assertRaises(ValueError):
            probe.comparison_chance(4, 3, 2, 2)

    def test_variance_and_signal(self):
        # Enumerate every combination of two binary independent draws.
        x, z = np.array(list(itertools.product([-1., 1.], repeat=2))).T[:, :, None]
        for twin, expected in [(-x, 0.), (x, 2.), (z, 1.)]:
            result = probe.measure(probe.contributions(3+x, 3+twin, 3+z))
            self.assertEqual(result["conditional_noise"], 1.)
            self.assertEqual(result["split_power"], 9.)
            self.assertEqual(result["twin_over_two_iid"], expected)

    def test_bootstrap(self):
        a = np.arange(1., 21.)[:, None]
        v = probe.contributions(a, a, -a)
        out = probe.clustered(v, np.arange(20)//2, 1.25)
        self.assertEqual(out["clusters"], 10)
        self.assertEqual(out["equal_cost_ci95"], [2.5, 2.5])

    def test_invalid(self):
        x = np.ones((7, 2))
        with self.assertRaises(ValueError):
            probe.measure(probe.contributions(x, x, x))
        with self.assertRaises(ValueError):
            probe.contributions(x, x, x[:3])
        with self.assertRaises(ValueError):
            probe.clustered(probe.contributions(x, x, -x), np.zeros(7))
        with self.assertRaises(ValueError):
            probe.paired_tilt(x[:, 0], x[:, 0], 2*x, .5)

    def test_tilt(self):
        x = np.array([-2., -1., 1., 2.])
        h = np.stack([np.sign(x), x/2], axis=1)
        y = x**2+3*x
        delta = probe.paired_tilt(y, y[::-1], h, .4)
        np.testing.assert_allclose(delta.mean(0), (.4*h*y[:, None]).mean(0))
        self.assertAlmostEqual(probe.paired_tilt(y, y[::-1], h, 0).sum(), 0.)

    def test_toy(self):
        out = probe.toy()
        self.assertLess(out["linear_plus_quadratic_1.0"]["twin_over_two_iid"], 1)
        self.assertGreater(out["linear_plus_quadratic_0.25"]["twin_over_two_iid"], 1)

    def test_archive(self):
        def check(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    check(a[key], b[key])
            else:
                np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
        out = reanalyse.compute()
        check(out, json.loads(Path(__file__).with_name("derived.json").read_text()))
        self.assertEqual(out["B3"]["max_within_block_range"], 0.)
        self.assertEqual(out["lane"]["coarse_and_lite_union_lower_count"], 136)
        self.assertEqual(out["B3"]["C20"]["main"]["shared"]["discordant_of_768"], 7)


if __name__ == "__main__":
    unittest.main()
