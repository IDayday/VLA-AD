import csv
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ["tools", "code", "code/whole15"]]
import analyze
import spec
from r2_policy import family, A
from motivation import analyze as motivation


class Evidence(unittest.TestCase):
    def test_schedules(self):
        self.assertEqual(
            [len(spec.config(k)["stops"]) for k in ["public", "e170"]], [44, 70]
        )
        self.assertEqual(
            spec.config("public")["stops"][-1] + 15000, spec.config("e170")["stops"][-1]
        )
        self.assertEqual(spec.schedule("e170", 15001), (0, 0, 0.2))
        self.assertEqual(spec.schedule("public", 1615), (1, 0, 0.2))

    def test_session_statistics(self):
        rows = analyze.comparisons()
        actual = analyze.rows("effects.csv")
        self.assertEqual(len(rows), len(actual))
        for a, b in zip(rows, actual):
            for k, v in a.items():
                if type(v) == str:
                    self.assertEqual(b[k], v)
                else:
                    self.assertAlmostEqual(float(b[k]), v, places=8)
        scores = analyze.rows("scores.csv")
        self.assertEqual(len(scores), 145)
        best = max(
            (float(r["PDMS"]), r["model"])
            for r in scores
            if r["model"].endswith("/full")
        )
        self.assertEqual(best[1], "C2/9684/full")
        self.assertAlmostEqual(best[0], 91.6483571, places=6)
        self.assertEqual(len(analyze.rows("joint.csv")), 38)

    def test_grid(self):
        p = np.zeros((2, 8, 3), dtype=np.float32)
        p[0, :, 0] = np.arange(1, 9)
        q = family(p)
        np.testing.assert_array_equal(q[:, 0], p)
        np.testing.assert_allclose(q[0, :10, -1, 0], 8 + A[:10])
        self.assertTrue(np.all(q[1, 10:, :, 0] == 0))

    def test_coexistence(self):
        y = np.ones((2, 16, 7))
        y[:, :, 3] = 0.4
        y[:, :, 0] = 0.75
        y[:, 1, 3] += 0.06
        y[:, 1, 0] += 0.025
        y[0, 3, 1] = 0.0
        y[0, 3, 0] = 0.0
        result = motivation(y, 0.02)
        self.assertEqual(result["progress_opportunity"], 2)
        self.assertEqual(result["opportunity_then_violation"], 1)

    def test_counts(self):
        for row in analyze.rows("motivation.csv"):
            sizes = [
                int(row[k])
                for k in (
                    "scenes",
                    "admissible",
                    "progress_opportunity",
                    "opportunity_then_violation",
                )
            ]
            self.assertEqual(sizes, sorted(sizes, reverse=True))
        for r in analyze.rows("pairs.csv"):
            self.assertTrue(0 <= int(r["active"]) <= int(r["possible"]))


if __name__ == "__main__":
    unittest.main()
