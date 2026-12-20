import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

import segments


class SegmentTests(unittest.TestCase):
    def test_live_blocks(self):
        seq = np.arange(2800, dtype=np.float32)[:, None]
        tokens = np.broadcast_to(seq, (2800, 1536))
        b = segments.blocks(tokens)
        self.assertEqual(b.shape, (28, 1536))
        self.assertEqual(b.dtype, np.float32)
        np.testing.assert_array_equal(b[:, 0], 100 * np.arange(28) + 49.5)
        with self.assertRaises(ValueError):
            segments.blocks(tokens[:2799])
        with self.assertRaises(ValueError):
            segments.blocks(tokens.astype(np.uint16))
        with self.assertRaises(ValueError):
            segments.blocks(np.broadcast_to(np.float32(np.nan), tokens.shape))

    def test_private_archive(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            out = root / "cache" / "seq.npz"
            ids = np.array([1, 0])
            index = np.array(["a", "b"])
            np.save(root / "tokens.npy", index)
            (root / "complete").write_text(hashlib.sha256(index.tobytes()).hexdigest())
            gen = np.random.default_rng(341)
            expected = []
            x = np.zeros((2, 1760), np.float32)
            with (root / "vision.dat").open("wb") as stream:
                for row in range(2):
                    raw = gen.standard_normal((2800, 1536), dtype=np.float32) - row
                    raw.view(np.uint32)[:] &= np.uint32(0xffff0000)
                    (raw.view(np.uint32) >> 16).astype(np.uint16).tofile(stream)
                    expected.append(segments.blocks(raw))
                    x[row, :1536] = raw.mean(0, dtype=np.float64)
            segments.build(root, root, ids, x[ids], out)
            with self.assertRaises(FileExistsError):
                segments.build(root, root, ids, x[ids], out)
            with np.load(out, allow_pickle=False) as a:
                self.assertEqual(set(a.files), {"row", "blocks"})
                np.testing.assert_array_equal(a["row"], ids)
            np.testing.assert_array_equal(segments.read(out, [0, 1], x), expected)
            np.testing.assert_array_equal(segments.read(out, [1], x[1:]), expected[1:])
            with self.assertRaises(AssertionError):
                segments.read(out, ids, x)
            for bad in ([1, 1], [0, 2], [-1, 1], [0.0, 1.0]):
                with self.assertRaises(ValueError):
                    segments.read(out, bad, x)
            other = root / "invalid.npz"
            with self.assertRaises(AssertionError):
                segments.build(root, root, ids, x, other)
            (root / "complete").write_text("incorrect")
            with self.assertRaises(ValueError):
                segments.build(root, root, ids, x[ids], other)
            self.assertFalse(other.exists())


if __name__ == "__main__":
    unittest.main()
