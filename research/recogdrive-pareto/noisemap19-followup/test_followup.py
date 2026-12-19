"""Offline tests use synthetic inputs only. No weights, CUDA or NAVSIM required."""
from types import SimpleNamespace as NS
import unittest
import numpy as np

from pilot import accumulate, ok, mode, score_arrays, report_metrics, SOURCES, inputs
from sampler_factorial import ARMS, generate


class Array(np.ndarray):
    """Small test double for tensor operations in the five-step loop."""
    def flatten(self, start=0, end=-1):
        i, j = start % self.ndim, end % self.ndim
        return self.reshape(*self.shape[:i], -1, *self.shape[j+1:])

    def norm(self, dim):
        return np.linalg.norm(self, axis=dim).view(Array)

    def expand(self, *shape):
        s = [self.shape[i] if n == -1 else n for i, n in enumerate(shape)]
        return np.broadcast_to(self, s).view(Array)

    def new_full(self, shape, value):
        return np.full(shape, value).view(Array)

    def contiguous(self):
        return np.ascontiguousarray(self).view(Array)

    def exp(self):
        return np.exp(self)

    def clamp_min(self, x):
        return np.maximum(self, x)

    def clamp(self, a, b):
        return self.clip(a, b)


def mock_call(model, ctx, x, ts, idx, det):
    np.testing.assert_array_equal(ts, 80 - 20 * idx)
    # Distinct variance for D and N. DS must fetch the native variance.
    return x * .5 + (0 if det else .1), np.full_like(x, 2 * np.log(.01 if det else .1))


class FollowupTests(unittest.TestCase):
    def test_sampler(self):
        model = NS(ddim_t=[np.array(i).view(Array) for i in range(80, -1, -20)],
                   denorm_odo=lambda x: x)
        z = np.zeros((2, 4, 8, 3)).view(Array)
        e = np.full((2, 4, 5, 8, 3), 2.).view(Array)
        expected = [0, .1, .1, .2]
        for arm, update in zip(ARMS, expected):
            pred = generate(model, None, z, e, arm, mock_call)
            np.testing.assert_allclose(pred, update * 1.9375, atol=1e-7)
            zero = generate(model, None, z, e * 0, arm, mock_call)
            np.testing.assert_allclose(zero, (.1 if arm[0] == "N" else 0) * 1.9375)
        with self.assertRaises(ValueError):
            generate(model, None, z, e, "bad", mock_call)
        with self.assertRaises(ValueError):
            generate(model, None, z, e[:, :2], "NS", mock_call)

    def test_pairing(self):
        def rand(pair, seed, shape, dev):
            return np.random.default_rng(seed).standard_normal((len(pair), *shape)).view(Array)
        mock = NS(torch=NS(as_tensor=lambda a, device: a.view(Array)), random=rand)
        anchor = np.ones((2, 4, 8, 3))
        z, e = inputs(mock, [0, 1], anchor, 16, None)
        self.assertEqual(e.shape, (2, 64, 5, 8, 3))
        np.testing.assert_equal(e[:, :16], e[:, 48:])
        np.testing.assert_allclose(np.linalg.norm(z["matched"], axis=(-2, -1)), np.sqrt(24))
        for source in SOURCES[:-1]:
            np.testing.assert_equal(z[source][:, ::16], z[source][:, 15::16])
        self.assertFalse(np.array_equal(z["redraw"][:, 0], z["redraw"][:, 1]))

    def test_denominators(self):
        targets = np.zeros((4, 8, 3))
        p = np.zeros((4, 16, 8, 3))
        p[0, :12, :, 0] = .5
        p[0, 12:, :, 0] = .51
        valid = np.ones((4, 16), bool)
        lanes = np.array([14, -1, 14, 14])
        labels = np.repeat(lanes[:, None], 16, 1)
        fields = score_arrays(targets, lanes, p, valid, labels, np)
        fields["tracked"] = fields["ade"]
        fields["pdms"] = 100 * valid
        f = lambda *x: np.array(x, dtype=bool)
        counts = {}
        for source in SOURCES:
            for arm in ARMS:
                accumulate(counts, source + "/" + arm, fields, f(1,1,1,0), lanes >= 0,
                           f(0,1,0,0), f(1,1,0,0), np)
        data = report_metrics(counts, 16)
        self.assertEqual(counts["fixed/D0"]["all"]["targets"], 3)
        self.assertEqual(counts["fixed/D0"]["all"]["known"], 2)
        self.assertEqual(data["inverse/saved"]["geom_hits"]["D0"], 75)
        self.assertEqual(data["inverse/saved"]["geom_75"]["D0"], 100)
        self.assertIsNone(data["inverse/old_hit"]["semantic_hits"]["DS"])
        self.assertEqual(data["redraw/all"]["passes"]["interaction"], 0)

    def test_legacy(self):
        sc = np.ones((3, 7))
        sc[0, 3] = 0
        sc[1, 4] = .999999
        sc[2, 4] = .99
        np.testing.assert_equal(ok(sc), [True, True, False])
        xy = np.zeros((3, 8, 2))
        xy[:, :, 0] = np.arange(1, 9) / 2
        np.testing.assert_equal(mode(xy, 1., np.array([3, -1, -2])), [31, -1, -1])


if __name__ == "__main__":
    unittest.main()
