import unittest
import numpy as np
from labels import road_return, local_return, dedup
from catalog import motion, mf


class Rules(unittest.TestCase):
    def test_reentry(self):
        lane = np.full((5, 41), 11)
        lane[0, 10:16] = 12
        lane[1, 10:] = 12
        lane[2, 10:15] = 12
        lane[3, 10:18] = -1
        d = np.zeros_like(lane, float)
        d[4, 12:17] = 0.95
        turn, side = road_return(lane, d, np.ones_like(lane), np.ones(5, bool), 10)
        self.assertEqual(turn.tolist(), [True, False, False, False, False])
        self.assertEqual(side.tolist(), [False, False, False, False, True])

    def test_frame_shape(self):
        p = np.zeros((3, 8, 3))
        p[:, :, 0] = np.arange(1, 9)
        p[0, 2:5, 1] = 1.3
        p[1, 3:, 1] = 3.5
        self.assertEqual(local_return(p).tolist(), [True, False, False])
        np.testing.assert_allclose(motion(p)[2], [7, 0, 0, 2, 4, 6, 8, 0, 0, 0])

    def test_dedup(self):
        tr = np.zeros((5, 8, 3))
        tr[:, 0, 0] = [0, 0.125, 0.375, 0, 0]
        ctx = dict(track=tr, executed=np.array([1, 1, 1, 2, 2]), offset=[0, 4, 5])
        self.assertEqual(
            dedup(ctx, np.ones(5, bool)).tolist(), [True, False, True, True, True]
        )
        self.assertEqual(
            dedup(ctx, np.array([False, True, True, True, True])).tolist(),
            [False, True, True, True, True],
        )

    def test_speed_and_turn(self):
        a = np.zeros((8, 8, 3))
        a[1:, :, 0] = np.arange(1, 9)
        a[2, 4:, 0] += np.arange(1, 5) * 0.4
        a[3, 4:, 0] -= np.arange(1, 5) * 0.4
        a[4:, :, 2] = np.deg2rad([8.0, 20.0, -8.0, -20.0])[:, None]
        np.testing.assert_array_equal(mf.classify(a), np.arange(8))


if __name__ == "__main__":
    unittest.main()
