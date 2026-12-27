"""Synthetic regression cases for the loss tables. No server data needed."""
import unittest

import numpy as np

if __package__:
    from .loss_events import REQUEST, events, fresh_events, scene_events
else:
    from loss_events import REQUEST, events, fresh_events, scene_events


def panel(n=1):
    a = np.ones((n, 8, 2, 9))
    a[..., 0] = .90
    a[..., 8] = REQUEST
    return a


class LossEventsTest(unittest.TestCase):
    def test_cube(self):
        a = panel()
        b = a.copy()
        for i in range(8):
            b[:, i, :, 0] = .9 if i & 4 else .89
            b[:, i, :, 7] = int(i & 2 != 0)
            b[:, i, :, 8] = i if i & 1 else (i + 1) % 8
        b[:, 0, :, 1] = b[:, 0, :, 4] = 0.
        a[:, 0, 1, 0] = .89
        x = events(a, b, REQUEST)
        cells = [k for k in x if k.startswith("W90_s")]
        self.assertEqual(len(cells), 8)
        np.testing.assert_array_equal(sum(x[k] for k in cells), x["W90_old"])
        np.testing.assert_array_equal(x["W90_s1p1m1"], x["W90_kept"])
        for i in range(8):
            s, p, m = f"{i:03b}"
            self.assertEqual(x[f"W90_s{s}p{p}m{m}"].sum(), 2 if i else 1)
        self.assertEqual(x["W90_lost_fail_NC"].sum(), 1)
        self.assertEqual(x["W90_lost_fail_TTC"].sum(), 1)
        self.assertEqual(x["W90_lost_S_old"].sum().round(5), 11.7)
        self.assertTrue(all(f.shape == (1, 8, 2) for f in x.values()))

    def test_substitution_and_repeat(self):
        a = panel(2)
        b = a.copy()
        # Old repeated 0,1 -> repeated 0,2. The surviving pair is different.
        a[0, 2:, :, 0] = 0.
        b[0, 1, :, 0] = b[0, 3:, :, 0] = 0.
        # Old single hit for 3 switches key. 4 loses one key, keeping the other.
        a[1, 3, 1, 0] = b[1, 3, 0, 0] = b[1, 4, 1, 0] = 0.
        x, y = events(a, b), scene_events(a, b)
        self.assertTrue(all(f.shape == (2,) for f in y.values()))
        self.assertEqual(x["W90_lost_other_hit"].sum(), 2)
        self.assertEqual(x["W90_lost_other_added"].sum(), 1)
        self.assertEqual(x["W90_lost_other_kept"].sum(), 1)
        self.assertEqual(x["W90_lost_both_miss"].sum(), 2)
        self.assertEqual(y["W90_repeat_blank_n"].tolist(), [1, 0])
        self.assertEqual(y["W90_repeat_partial_n"].tolist(), [0, 1])
        self.assertEqual(y["W90_any2_kept"].tolist(), [True, True])
        self.assertEqual(y["W90_any2_same"].tolist(), [False, True])
        self.assertEqual(y["W90_any2_replaced"].tolist(), [True, False])
        self.assertEqual(y["W90_nostop_any2_kept"].tolist(), [False, True])
        self.assertEqual(y["W90_other_only_n"].tolist(), [0, 1])
        self.assertEqual(y["W90_other_hit_n"].tolist(), [0, 2])
        self.assertEqual(y["W90_repeat_stop_kept"].tolist(), [True, True])

    def test_independent_probe(self):
        a = panel()
        b = a.copy()
        b[0, 5, 0, 0] = b[0, 6, :, 0] = b[0, 7, :, 0] = 0.
        fresh = np.repeat(a[:, :, :1], 3, axis=2)
        fresh[0, 6, :2, 0] = fresh[0, 7, :, 0] = 0.
        x = fresh_events(a, b, fresh)
        self.assertTrue(all(f.shape == (1, 8, 2) for f in x.values()))
        self.assertEqual(x["fresh_W90_lost_hit"].sum(), 3)
        self.assertEqual(x["fresh_W90_lost_miss"].sum(), 2)
        self.assertEqual(x["fresh_W90_lost_successes"].sum(), 5)
        self.assertEqual(x["fresh_W90_lost_draws"].sum(), 15)
        self.assertEqual(x["fresh_W90_lost_other_hit"].sum(), 1)
        self.assertEqual(x["fresh_W90_lost_both_miss_hit"].sum(), 2)


if __name__ == "__main__":
    unittest.main()
