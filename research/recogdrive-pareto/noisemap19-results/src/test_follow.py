import numpy as np
import unittest
from design import masks, response
from data19 import ok, mode, features, bootstrap
from topology import corridor, relation, stable, dual, signatures, interval


class Test(unittest.TestCase):
    def test_tracking(self):
        t = 0.5 * np.arange(1, 9)
        v = 3
        p = np.stack((v * t + 1.5 * t**2, t * 0), 1)[None]
        self.assertAlmostEqual(features(p, v)[1][0], 0.0)
        self.assertEqual(mode(p, v, np.array([-1]))[0], -1)
        y = np.ones((1, 7))
        y[:, 3] = 0
        self.assertTrue(ok(y)[0])
        y[:, 4] = 0.99
        self.assertFalse(ok(y)[0])

    def test_event(self):
        g = corridor([(5, 1, 2), (6, 2, 3), (7, 3, 4), (8, 3, 9)])
        self.assertEqual(g[1], g[3])
        self.assertNotEqual(g[7], g[8])
        self.assertEqual(stable(np.array([1, 2, 2, 2, 2])), (2, 1))
        self.assertEqual(stable(np.array([1, 1, 1, 2, 2])), (-1, -1))
        self.assertNotEqual(relation((1, 3), (5, 7)), relation((5, 7), (1, 3)))
        self.assertEqual(relation(None, (3, 4)), -1)
        self.assertIsNone(interval([0, 1, 1, 0, 1, 0]))
        x = signatures([None, None, (1, 2), (1, 2)])
        self.assertFalse((x[0] >= 0) and x[0] == x[1])
        for k in (1, 4, 16, 64):
            self.assertAlmostEqual(dual(0.2, 0, k), 0)
        self.assertAlmostEqual(dual(0.2, 0.4, 1), 0)

    def test_swap(self):
        t = np.arange(4 * 8 * 3).reshape(1, 4, 8, 3)
        for order, r in [([0, 1, 2, 3], 1), ([1, 0, 3, 2], -1), ([0, 0, 2, 2], 0)]:
            np.testing.assert_allclose(response(t[:, order], t)[0], r)
        self.assertFalse(np.array([True, False]).all())

    def test_normalization(self):
        v = np.array([[1, 1, 1, 1], [1, 0, 1, 1], [0, 0, 0, 0]], bool)
        active = v.any(-1)
        p = masks(v[active])
        self.assertEqual(p["valid"].sum(), p["random"].sum())
        x = np.arange(12).reshape(3, 4)
        w = v / v.sum(-1, keepdims=True).clip(1)
        self.assertTrue(np.isfinite(w).all())
        self.assertEqual((x * w).sum(-1)[0], x[0].mean())
        self.assertEqual((x * w).sum(-1)[-1], 0.0)
        # 16 ranks x 2 accumulations x 2 scenes, each frame has unit mass.
        q = np.resize(w[active], (16, 2, 2, 4))
        y = np.arange(q.size).reshape(q.shape)
        self.assertEqual((q * y).sum(-1).mean(), (q * y).sum((-1, -2)).mean() / 2)

    def test_paired(self):
        f = bootstrap([dict(log=l + "_0_1") for l in ["a", "a", "b"]])
        self.assertEqual(f(np.array([1, 1, 1]), np.ones(3)), [1, 1, 1])
        self.assertIsNone(f(np.zeros(3), np.zeros(3)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
