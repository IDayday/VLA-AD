"""Small deterministic checks. No NAVSIM data or network required."""

import unittest
import numpy as np
from st19 import V, S, T, clock


class TimingTest(unittest.TestCase):
    def test_integration(self):
        np.testing.assert_allclose(V @ np.ones(16), T)
        np.testing.assert_allclose(S @ np.ones(16), 0.5 * T * T)

    def test_conflict(self):
        cap = T * 0 + 15
        self.assertIsNone(clock(6.0, 0.0, 24.0, 6.0, cap, T * 0 + 10, T * 0 + 9))
        self.assertIsNone(clock(6.0, 0.0, 20.0, 5.0, cap, T * 0, T * 0 + 0.3))

    def test_slots(self):
        # Same moving obstacle and two distinct spacetime constraints.
        v = 7.0
        pos = T * 7
        cap = T * 0 + 15
        occupied = T >= 2.5
        lo = pos * 0
        hi = pos * 0 + 60
        lead = clock(v, 0.0, 39.0, 11.0, cap, np.where(occupied, pos + 4, lo), hi)
        trail = clock(v, 0.0, 17.0, 4.0, cap, lo, np.where(occupied, pos - 4, hi))
        assert lead is not None and trail is not None
        use = occupied[1::2]
        self.assertTrue(np.all(lead[use] >= pos[1::2][use] + 4 - 1e-5))
        self.assertTrue(np.all(trail[use] <= pos[1::2][use] - 4 + 1e-5))

    def test_cruise_cap(self):
        s = clock(6.0, 0.0, 26.0, 7.0, np.full(16, 6.0), T * 0, 6 * T)
        np.testing.assert_allclose(s, T[1::2] * 6, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
