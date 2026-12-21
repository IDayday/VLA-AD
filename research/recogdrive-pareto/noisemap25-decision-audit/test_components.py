"""Synthetic CPU checks. No access to a model, recovered archive or held labels."""
import unittest
from itertools import permutations

import numpy as np

from components import FACTORS, FULL, Z, analyze, formula, subset_name


def labels(parts):
    y = np.ones((*parts.shape[:2], 9))
    y[..., 1:6] = parts
    y[..., 0] = formula(parts)
    y[..., 7] = (y[..., [1, 2, 4, 5, 6]] >= .999999).all(-1)
    y[..., 8] = Z
    return y


class TestComponents(unittest.TestCase):
    def test_gate_and_rescue(self):
        pred = np.ones((3, 16, 5))
        pred[:, 1:, 0] = .1
        pred[:, 0, 0] = [.95, .70, .50]
        pred[:, 1, 0] = [.95, .67, .10]
        truth = pred.copy()
        truth[:, :, 0] = 0
        truth[:, 1, 0] = 1
        y = labels(truth)
        y[1, 1, 8] = 2  # S=1 is not necessarily W90
        y[2, 1, [6, 7]] = 0  # DDC alters F only
        data, sets, phi = analyze(formula(pred), pred, y)
        self.assertEqual(len(sets), 32)
        np.testing.assert_array_equal(data["S"], 0)
        np.testing.assert_array_equal(data["rescue_below60"], 1)
        np.testing.assert_array_equal(data["rescue_all_high_Qlt80_rate"], [0, 1, 1])
        np.testing.assert_array_equal(data["rescue_winner_Qlt60_rate"], [0, 0, 1])
        for i, key in enumerate(("lt1", "1to5", "ge5")):
            np.testing.assert_array_equal(data["margin_"+key+"_large_loss"], np.eye(3)[i])
        np.testing.assert_array_equal(sets["NC+DAC"]["S"], 1)
        np.testing.assert_array_equal(sets["EP"]["S"], 0)
        np.testing.assert_array_equal(sets["NC"]["W90"], [1, 0, 0])
        np.testing.assert_array_equal(sets["NC"]["F"], [1, 1, 0])
        for k in FACTORS:
            np.testing.assert_allclose(phi[k], float(k == "NC"), atol=1e-12)

    def test_permutation_average_and_harm(self):
        rng = np.random.default_rng(71)
        pred = rng.random((30, 16, 5))
        y = labels(rng.random(pred.shape))
        data, sets, phi = analyze(formula(pred), pred, y)
        np.testing.assert_array_equal(sets[subset_name(FULL)]["S"], y[..., 0].max(1))
        np.testing.assert_array_equal(sets["raw"]["S"], data["S"])
        self.assertTrue(any((v < 0).any() for v in phi.values()))
        expected = np.zeros((5, len(y)))
        for order in permutations(range(5)):
            mask = 0
            for j in order:
                before = sets[subset_name(mask)]["S"]
                mask |= 1 << j
                expected[j] += (sets[subset_name(mask)]["S"]-before)/120
        np.testing.assert_allclose(np.stack(list(phi.values())), expected, atol=1e-12)
        for v in sets.values():
            np.testing.assert_allclose(v["gain"]-v["harm"], v["delta_S"])

    def test_float32_identity_and_bad_archive(self):
        pred = np.random.default_rng(18).random((15, 16, 5)).astype("f")
        y = labels(pred).astype("f")
        q = formula(pred)
        data, _, phi = analyze(q, pred, y)
        np.testing.assert_allclose(data["regret"], 0)
        np.testing.assert_allclose(np.stack(list(phi.values())), 0)
        with self.assertRaises(ValueError):
            analyze(q[:, :8], pred, y)
        with self.assertRaises(AssertionError):
            analyze(q+.01, pred, y)
        y[2, 1, 0] += .01
        with self.assertRaises(AssertionError):
            analyze(q, pred, y)
        pred[0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            analyze(q, pred, y)


if __name__ == "__main__":
    unittest.main()
