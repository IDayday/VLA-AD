"""Synthetic checks for matched supervision. No private inputs."""
import json
from pathlib import Path
import unittest

import numpy as np

from targets27 import export, pairs


def archive(n):
    y = np.ones((n, 3, 8, 9), dtype=np.float32)
    y[..., 8] = np.arange(8)
    return y


def set_score(y, z, scores):
    y[:, :, z, 0] = scores
    y[:, :, z, 3] = (np.asarray(scores)*12 - 7)/5


class TestTargets(unittest.TestCase):
    def test_filters_and_thresholds(self):
        y = archive(1)
        set_score(y, 1, [.75, .90, .84])  # both boundaries
        set_score(y, 2, [.76, .90, .88])  # insufficient gap
        set_score(y, 3, [.60, .89, .88])  # missing W90
        set_score(y, 4, [.60, .95, .95])
        y[0, 0, 4, 8] = 2                 # low draw executed another request
        set_score(y, 5, [.60, .95, .95])
        y[0, 0, 5, 6:8] = 0               # low draw failed DDC
        set_score(y, 6, [.70, .95, .95])  # first max
        idx, report = pairs(y)
        np.testing.assert_array_equal(idx["z"], [1, 6])
        np.testing.assert_array_equal(idx["good"], [1, 1])
        self.assertEqual(report["by_request_0_to_7"], [0, 1, 0, 0, 0, 0, 1, 0])
        self.assertEqual(report["covered_frames"], 1)
        self.assertEqual(report["cell_fraction"], .25)

    def test_unbiased_control_includes_winner(self):
        y = archive(3000)
        set_score(y, 0, [.60, .78, .98])
        set_score(y, 7, [.60, .78, .98])
        y[:, 1, 7, 8] = 0
        idx, report = pairs(y)
        np.testing.assert_array_equal(idx["control"], pairs(y)[0]["control"])
        for z, expected in ((0, [1/3]*3), (7, [.5, 0., .5])):
            freq = np.bincount(idx["control"][idx["z"] == z], minlength=3)/len(y)
            np.testing.assert_allclose(freq, expected, atol=.04)
        self.assertEqual(report["pairs"], 6000)
        json.dumps(report, allow_nan=False)

    def test_empty_and_bad_layout(self):
        y = archive(4)
        idx, report = pairs(y)
        self.assertFalse(len(idx["i"]))
        self.assertIsNone(report["matched"])
        json.dumps(report, allow_nan=False)
        with self.assertRaises(ValueError):
            pairs(y[..., :7])
        y[0, 0, 1, 7] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent F"):
            pairs(y)
        with self.assertRaises(ValueError):
            export(Path("relative"))


if __name__ == "__main__":
    unittest.main()
