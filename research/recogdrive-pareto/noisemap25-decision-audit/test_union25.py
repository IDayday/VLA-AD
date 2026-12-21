"""CPU checks with synthetic outcomes only."""
import io
import unittest
from unittest.mock import Mock

import numpy as np

from union25 import changes, read_live, sha, summarize


class TestUnion(unittest.TestCase):
    def setUp(self):
        self.s = np.zeros((1, 2, 16))
        self.s[0, :, :4] = [[.2, .7, .9, 1], [.6, .4, .5, .9]]
        self.p = np.array([[[0, 1, 1, 2], [0, 1, 2, 2]]])

    def test_overlap_and_key_isolation(self):
        d = summarize(self.s, self.p)
        np.testing.assert_allclose(d["union_S"], [[.9, .6]])
        np.testing.assert_allclose(d["recovered"], [[.7, 0]])
        np.testing.assert_allclose(d["uncovered"], [[.1, .3]])
        np.testing.assert_allclose(d["overlap"], [[1, 0]])
        np.testing.assert_array_equal(d["distinct_slots"], [[3, 3]])
        np.testing.assert_array_equal(d["rescue_to90"], [[True, False]])
        np.testing.assert_array_equal(d["lost90"], [[False, True]])

    def test_unanimous_and_full_union(self):
        same = summarize(self.s, np.zeros_like(self.p))
        np.testing.assert_allclose(same["unanimous_loss"], same["parent_regret"])
        both = summarize(self.s, np.concatenate([self.p, np.full_like(self.p, 3)], axis=2))
        np.testing.assert_allclose(both["recovered"], both["parent_regret"])
        np.testing.assert_array_equal(both["distinct_slots"], [[4, 4]])

    def test_partition(self):
        d = changes(self.s,self.p[...,0],self.p[...,3])
        np.testing.assert_allclose(d["severe"],[[.7,0]])
        np.testing.assert_allclose(d["mid"],[[0,-.1]])
        np.testing.assert_allclose(d["rest"],0)
        np.testing.assert_array_equal(d["new_collapse"],[[False,True]])

    def test_bad_slots(self):
        for bad in (self.p.astype(float), self.p-1, self.p+16):
            with self.assertRaises(ValueError):
                summarize(self.s, bad)

    def test_archive_verification(self):
        y = np.repeat(self.s[..., None], 9, axis=-1)
        f = io.BytesIO()
        np.savez(f, arm="A", k=16, keys=[91, 137], row=[55], digest="abc",
                 chosen=[[3, 0]], z=[[1, 0]], y=y[[[0, 0]], [[0, 1]], [[3, 0]]])
        raw, h = f.getvalue(), sha(f.getvalue())
        path = Mock()
        path.read_bytes.return_value = raw
        np.testing.assert_array_equal(read_live(path, h, "A", "abc", [55], y), [[3, 0]])
        with self.assertRaises(ValueError):
            read_live(path, "bad", "A", "abc", [55], y)
        with self.assertRaises(AssertionError):
            read_live(path, h, "A", "abc", [54], y)
        with self.assertRaises(AssertionError):
            read_live(path, h, "A", "abc", [55], y[:, :, ::-1])


if __name__ == "__main__":
    unittest.main()
