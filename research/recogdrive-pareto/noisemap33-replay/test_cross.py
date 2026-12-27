"""Small synthetic examples. No checkpoints, files, accelerator or simulator."""
import unittest
import numpy as np

from cross import LIVE, cached, joint, live_events, requests


class CrossTests(unittest.TestCase):
    def test_request_and_origin(self):
        p = np.zeros((3, 8))
        p[:, [1, 2, 3]] = [.4, .4, .2]
        z = requests({"pi": p}, np.array([1, 3, 0]))
        np.testing.assert_array_equal(z["live"], [1, 1, 1])
        np.testing.assert_array_equal(z["alt_live"], [2, 1, 1])
        row = np.arange(6)[None, :, None] + np.zeros((3, 6, 9))
        g = dict(z=np.array([1, 1, 3]), alt_z=np.array([2, 1, 2]),
                 live=row, alt_live=row+10, audit=np.zeros((3, 8, 2, 9)))
        got, src = cached(g, z["alt_live"], [LIVE[4], LIVE[1]])
        np.testing.assert_array_equal(src, [2, 1, 0])
        np.testing.assert_array_equal(got[:2, :, 0], [[14, 11], [4, 1]])
        self.assertTrue(np.isnan(got[2]).all())
        _, src = cached(g, z["alt_live"], [320201])
        self.assertFalse(src.any())

    def test_missing_and_allowed(self):
        y = np.zeros((1, 6, 9))
        y[..., 0] = [.9, .89, .95, .95, 0, np.nan]
        y[..., 7] = [1, 1, 1, 0, 0, 0]
        y[..., 8] = [2, 2, 1, 2, 3, 0]
        v = live_events(y, np.array([2]), np.array([1]))
        self.assertTrue(all(t.shape == (1, 6) for t in v.values()))
        self.assertEqual(v["observed"].sum(), 5)
        self.assertEqual(v["W90"].sum(), 1)
        self.assertEqual(v["W"].sum(), 2)
        self.assertEqual(v["feasible_allowed"].sum(), 2)
        self.assertEqual(v["blocked_execution"].sum(), 1)
        self.assertEqual(v["zero"].sum(), 1)

    def test_joint_masks(self):
        a = np.zeros((2, 8, 2, 9))
        a[..., 8] = np.arange(8)[None, :, None]
        a[:, :3, :, 0] = .9
        a[:, :3, :, 7] = 1
        a[1, 2, 0, 0] = .89
        p = np.zeros((2, 8))
        p[:, [0, 1, 2, 7]] = [.3, .4, .2, .1]
        v = joint(a, p, np.array([1, 1]))
        self.assertTrue(all(t.shape == (2,) for t in v.values()))
        np.testing.assert_allclose(v["C_pi_W90"], [.9, .7])
        np.testing.assert_array_equal(v["C_g_W90_no_stop"], [1, 0])
        np.testing.assert_allclose(v["C_g_WS"][0], .81*(1-.19**2))
        np.testing.assert_allclose(v["S_g_sum"], 1.8)
        masked = joint(a, p, np.array([1, 1]), blocked=np.array([0, 0]))
        np.testing.assert_array_equal(masked["any2_W90"], [1, 0])
        np.testing.assert_allclose(masked["C_pi_W90"], [6/7, 0])
        np.testing.assert_allclose(masked["C_pi_W"], [6/7, 6/7])
        self.assertTrue((p[:, 0] == .3).all())
        self.assertEqual(joint(a, p, [0, 0])["repeat_g_W_no_stop"].sum(), 0)


if __name__ == "__main__":
    unittest.main()
