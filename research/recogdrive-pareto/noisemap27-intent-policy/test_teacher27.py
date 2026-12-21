"""NumPy-only tests. No server cache, PyTorch, or real replay required."""
import json
import unittest

import numpy as np

from teacher27 import cache, choices, evaluate, groups, RULES


def labels(s):
    y = np.ones(s.shape + (9,), dtype=float)
    y[..., 0] = s
    y[..., 1] = y[..., 7] = s > 0
    y[..., 3] = np.maximum(0., (12*s - 7) / 5)
    y[..., 8] = np.arange(8)
    return y


class TestTeacher(unittest.TestCase):
    def test_rules_and_execution(self):
        s = np.zeros((1, 3, 8))
        s[0, :, 0] = [1, 0, 0]
        s[0, :, 1] = .91
        s[0, :, 2] = [.99, .89, .89]
        s[0, :, 3] = .98
        y = labels(s)
        y[..., 3, 8] = 4
        cache.validate(y)
        result = choices(y)
        self.assertEqual([result[a][0].item() for a in RULES], [3, 0, 1, 2])
        self.assertAlmostEqual(result["winner"][2]["peak_minus_selected_mean"].item(), 2/3)
        self.assertEqual(choices(y[:, :1])["repeat"][0].item(), 0)
        y[..., 1, 8] = 4
        self.assertEqual(choices(y)["repeat"][0].item(), 3)
        tie = choices(labels(np.ones_like(s)))
        self.assertTrue(all(z.item() == 0 and aux["tied_top"].item() for z, _, aux in tie.values()))

    def test_windows(self):
        keys = groups()
        self.assertEqual(keys.shape, (32, 3))
        for col in keys.T:
            np.testing.assert_array_equal(np.sort(col), np.arange(32))
        self.assertTrue(all(len(set(row)) == 3 for row in keys))

    def test_request_frequency_and_scene_matching(self):
        s = np.zeros((3, 48, 8))
        s[0, :, 0] = 1.
        s[1:, :, 1] = 1.
        logs = np.array([0, 0, 1])
        native = np.zeros(3, dtype=int)
        v = np.eye(8)[native]
        r = evaluate(labels(s), logs, native, v)
        c = r["request_controls"]
        self.assertEqual(c["constant_request"], 1)
        np.testing.assert_allclose(c["request_pct"]["mean32"], [25, 75] + [0]*6)
        self.assertAlmostEqual(c["always"]["always_1"]["S"][0], 75)
        self.assertAlmostEqual(c["mean32_minus_constant"]["S"][0], 25)
        self.assertAlmostEqual(c["Dense_minus_constant"]["S"][0], -50)
        self.assertAlmostEqual(c["Dense_minus_constant"]["gained"][0], 25)
        self.assertAlmostEqual(c["Dense_minus_constant"]["given_back"][0], 75)
        parts = c["mean32_minus_Dense_parts"]
        for k, expected in dict(frequency=37.5, between_logs=12.5, within_log=25, total=75).items():
            self.assertAlmostEqual(parts[k][0], expected)
        np.testing.assert_allclose(parts["total"], r["vs_Dense4096"]["mean32"]["S"])
        # Frame weighting prefers 0 (two 0.9 rows), but log weighting prefers 1.
        # Request 7 wins on every held key. It cannot change the discovery constant.
        s[:] = 0.
        s[:2, :32, 0], s[2, :32, 1], s[:, 32:, 7] = .9, 1., 1.
        c = evaluate(labels(s), logs, native, v)["request_controls"]
        self.assertEqual(c["constant_request"], 1)
        np.testing.assert_allclose(c["discovery_S_by_request"], [45., 50.] + [0]*6)
        self.assertAlmostEqual(c["always"]["always_7"]["S"][0], 100)

    def test_locked_redraws_and_log_balance(self):
        s = np.zeros((3, 48, 8))
        s[:, :32, 0] = .9
        s[:, 0, 1] = 1.
        s[:2, 32:, 0] = 1.
        s[2, 32:, 2] = 1.
        s[:, 32:, 3] = .98
        y = labels(s)
        y[0, 32:, 0, 8] = 4
        logs = np.array([0, 0, 1])
        native = np.ones(3, dtype=int)
        v = np.eye(8)[[3, 3, 3]]
        r = evaluate(y, logs, native, v)
        json.dumps(r, allow_nan=False)
        d = r["levels"]
        for key, expected in dict(S=50, zero=50, F=50, W=25, WS=25, W90=25, severe=50,
                                  new_collapse=50, selected_bias=40, within2_held16=50).items():
            self.assertAlmostEqual(d["mean3"][key][0], expected)
        self.assertAlmostEqual(d["winner3"]["peak_minus_held"][0], 100)
        self.assertAlmostEqual(d["Dense4096"]["within2_held16"][0], 100)
        self.assertAlmostEqual(d["mean_cyclic3"]["S"][0], 50)
        self.assertAlmostEqual(r["vs_Dense4096"]["mean32"]["S"][0], -48)
        self.assertAlmostEqual(r["vs_mean"]["winner3"]["S"][0], -50)
        # Changing only evaluation labels cannot affect any teacher's request.
        s[:, 32:, 0] = 0.
        s[:, 32:, 1] = 1.
        after = evaluate(labels(s), logs, native, v)["levels"]
        for rule in d:
            self.assertEqual(d[rule]["agreement_ref32"], after[rule]["agreement_ref32"])
        self.assertAlmostEqual(after["mean3"]["S"][0], 0)
        self.assertAlmostEqual(after["winner3"]["S"][0], 100)
        with self.assertRaises(ValueError):
            evaluate(y[:, :-1], logs, native, v)


if __name__ == "__main__":
    unittest.main()
