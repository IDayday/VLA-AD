import unittest
from importlib.util import find_spec

import numpy as np
import comfort38 as c


class TestComfort(unittest.TestCase):
    def test_trigger_shape_and_asymmetric_saturation(self):
        t = np.arange(41) * .1
        arr = np.zeros((3, 6, 41))
        arr[0, :, 0] = c.POS
        arr[1, :, 40] = -np.array(c.NEG)
        arr[2, 0, [1, 38]] = [-4., 2.45]
        d = c._summarize(arr, t)
        self.assertEqual(d["peak"].shape, (3, 6))
        np.testing.assert_equal(d["severity"][:2], 1.)
        np.testing.assert_equal(d["peak"][0], 0.)
        np.testing.assert_equal(d["peak"][1], 4.)
        np.testing.assert_equal(d["sign"][1], -1.)
        self.assertAlmostEqual(d["peak"][2, 0], 3.8)
        self.assertAlmostEqual(d["severity"][2, 0], 2.45/2.4)

    def test_linear_operators(self):
        t = np.arange(9) * .5
        fine = np.arange(41) * .1
        a, h, smooth, jerk, yaw_acc, yaw_rate = c._matrices()
        for x, y in ((a @ (t*t), 2.), (a @ t, 0.), (h @ t, fine),
                     (smooth @ fine, fine), (yaw_acc @ (.5*t*t), 1.),
                     (yaw_rate @ t, 1.)):
            np.testing.assert_allclose(x, y, atol=1.e-10)
        # Match the implemented 8-point smoother incl. its half-tick shift.
        from scipy.signal import savgol_filter
        sol = savgol_filter(savgol_filter(fine, 8, 2), 41, 2, deriv=1, delta=.1)
        np.testing.assert_allclose(jerk @ fine, sol, atol=1.e-10)

    @unittest.skipUnless(find_spec("torch"), "torch runtime")
    def test_proxy(self):
        import torch
        t = torch.arange(1, 9, dtype=torch.double) * .5
        plans = torch.zeros(6, 8, 3, dtype=torch.double)
        plans[0, :, 0] = -4.05 * .5 * t**2
        plans[1, :, 1] = 4.89 * .5 * t**2
        plans[2:4, :, 0] = .5*t*t + t**3/6
        plans[4, :, 2] = .5 * .30 * t**2
        plans[5, :, 2] = .95 * t
        plans.requires_grad_()
        i, sec, sign = np.arange(6), [0, .3, 2., 2., 4., 3.9], [-1., 1., 1., 1., 1., 1.]
        r = c.proxy(plans, i, sec, sign)
        np.testing.assert_allclose(r.detach().numpy()[[0, 1, 4, 5]], [1, 1, .30/1.93, 1], atol=1.e-8)
        g, = torch.autograd.grad(r.sum(), plans)
        self.assertTrue((c.proxy(plans - 1.e-5*g, i, sec, sign) < r).all())

    @unittest.skipUnless(find_spec("navsim"), "NAVSIM runtime")
    def test_matches_official_bits(self):
        from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as m
        t = np.arange(41) * .1
        x = np.random.default_rng(38).normal(size=(64, len(t), m.StateIndex.size()))
        x *= np.geomspace(.001, 50, len(x))[:, None, None]
        stats = c._summarize(c._traces(x, t, m), t)
        np.testing.assert_equal(stats["severity"] < 1., m.ego_is_comfortable(x, t))


if __name__ == "__main__":
    unittest.main()
