"""Known answers, synthetic examples and archive checks. No new driving results."""
from collections import defaultdict
from itertools import combinations, combinations_with_replacement, product
import json
from pathlib import Path
import unittest

import numpy as np

from mechanisms import (certified_upper, crossed, grid_types, policy_density_ratio,
                        tilt_sample)
from private_pairs import joint_report
from reanalyse import compute, discordance_bounds


class DesignTests(unittest.TestCase):
    def test_archive(self):
        expected = json.loads(Path(__file__).with_name("derived.json").read_text())
        self.assertEqual(compute(), expected)

    def test_sharp(self):
        for n in range(1, 5):
            values = defaultdict(list)
            for ks in combinations_with_replacement(range(17), n):
                key = (sum(ks), sum(k > 0 for k in ks), sum(k >= 12 for k in ks))
                values[key].append(sum(k * (16 - k) for k in ks) / (120 * n))
            for key, arr in values.items():
                self.assertEqual(discordance_bounds(*key, n), (min(arr), max(arr)))

    def test_oracle_joint(self):
        worlds = np.array(list(product([0, 1], repeat=3)))
        a, b = [worlds[worlds.sum(1) % 2 == i] for i in (0, 1)]
        for cols in combinations(range(3), 2):
            self.assertEqual(sorted(map(tuple, a[:, cols])), sorted(map(tuple, b[:, cols])))
        self.assertEqual([x.max(1).mean() for x in (a, b)], [0.75, 1])
        self.assertEqual([x.mean(0).max() for x in (a, b)], [0.5, 0.5])

    def test_visible_vs_privileged(self):
        # Worlds have opposite optimal actions, balanced; cue is correct with q.
        for q in (0.5, 0.65, 0.75, 0.9, 1.0):
            joint = np.array([[q, 1-q], [1-q, q]]) / 2
            self.assertAlmostEqual(joint.max(axis=0).sum(), q)
            self.assertAlmostEqual(joint.sum(), 1)
            self.assertEqual(q > 0.75, joint.max(axis=0).sum() > 0.75)

    def test_crossed(self):
        rng = np.random.default_rng(2764)
        h = np.sign(rng.normal(size=(6000, 6, 1, 1, 1)))
        u = rng.normal(size=(6000, 6, 3, 2, 1))
        v = np.sign(rng.normal(size=(6000, 6, 3, 1, 2)))
        su = np.sign(u)
        for y, truth in [(su*h + 0*v, [1, 1, 2/np.pi, 0]),
                         (su*v, [1, 0, 0, 0]),
                         (su + 0*v, [1, 1, 2/np.pi, 2/np.pi]),
                         (np.sign(np.abs(u)-0.67449) + 0*v, [1, 1, 0, 0])]:
            z = crossed(y, u)
            np.testing.assert_allclose(z["T"]-z["D"], z["interaction"], atol=1e-12)
            np.testing.assert_allclose([z[k].mean() for k in ("T","D","C","B")],
                                       truth, atol=0.024)
        with self.assertRaises(ValueError):
            crossed(y[:, :1], u[:, :1])

    def test_tilt(self):
        rng = np.random.default_rng(931)
        raw = rng.normal(size=(60000, 4))
        d = np.array([-1, 1, 0, 0])
        alpha = 0.4
        tilted = tilt_sample(raw, d, alpha, rng.random(len(raw)))
        np.testing.assert_allclose(np.linalg.norm(raw, axis=1), np.linalg.norm(tilted, axis=1))
        ratio = policy_density_ratio(raw, d, alpha)
        self.assertAlmostEqual(np.sign(tilted @ d).mean(), alpha, delta=0.012)
        self.assertAlmostEqual(np.mean(np.sign(raw @ d) * ratio), alpha, delta=0.012)
        kl = ((1+alpha)*np.log1p(alpha)+(1-alpha)*np.log1p(-alpha))/2
        self.assertAlmostEqual(np.log(policy_density_ratio(tilted, d, alpha)).mean(),
                               kl, delta=0.008)

    def test_private_summary_on_toy_data(self):
        raw = np.array([[0,1,1], [0,0,1], [0,1,0], [0,0,0]], bool)
        passed = np.array([[1,1,0], [1,0,1], [1,0,0], [1,0,1]], bool)
        known = np.ones_like(raw)
        known[3, 2] = False
        r = joint_report(raw, passed, known, [0, .75, 1], np.array([0,0,0,1]))
        self.assertEqual(r["any_unknown"], 1)
        self.assertEqual(r["oracle_unknown_as_miss"], 2)
        self.assertEqual(r["known_grid"], {"base_success":1,"other_gain":1,"raw_only":1})
        self.assertEqual(r["logs_n_J075_J1_any"], [[3,1,1,2], [1,0,0,0]])
        self.assertEqual(r["transitions_075_rows_to_1_cols"][3][2], 1)

    def test_grid(self):
        raw = np.array([[1, 1], [0, 1], [0, 1], [0, 0]], bool)
        passed = np.array([[1, 0], [1, 1], [1, 0], [1, 1]], bool)
        self.assertEqual(grid_types(raw, passed, 0).tolist(),
                         ["base_success", "other_gain", "raw_only", "no_raw"])
        g = np.linspace(0, 1, 11)
        self.assertLess(certified_upper(g, np.minimum(g-.8, .4-g), 1), 0)
        self.assertGreater(certified_upper([0, 1], [-.2, -.2], 1), 0)
        with self.assertRaises(ValueError):
            certified_upper(g, g, 0.1)


if __name__ == "__main__":
    unittest.main()
