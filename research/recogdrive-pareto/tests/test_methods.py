import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ["code", "code/unity14", "code/findings15"]]
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(
    torch is not None, "Install PyTorch to run the training mechanism tests."
)
class Methods(unittest.TestCase):
    def test_reflect(self):
        from reflect import reflect

        class Echo:
            def denorm_odo(self, x):
                return x

        torch.manual_seed(7)
        z = torch.randn(6, 8, 3, dtype=torch.float64)
        std = torch.rand_like(z) + 0.1
        mu = torch.randn_like(z)
        f = lambda x: reflect(Echo(), mu, std, x)
        torch.testing.assert_close(f(f(z)), z)
        torch.testing.assert_close(z[:, :, 2], f(z)[:, :, 2])
        torch.testing.assert_close(z.norm(), f(z).norm())

    def test_preference(self):
        from rules import relative

        y = torch.tensor([[0.82, 1.0, 1.0, 0.65, 1.0, 1.0, 1.0]])
        z = y.clone()
        z[:, 0] = 0.85
        z[:, 3] = 0.7
        self.assertEqual(relative(y, z, 1.0).item(), 1)
        self.assertEqual(relative(z, y, 1.0).item(), -1)
        self.assertEqual(relative(y, y, 1.0).item(), 0)
        z[:, 4] = 0.0
        self.assertEqual(relative(y, z, 1.0).item(), 0)

    def test_labels_and_updates(self):
        from heads import labels, fit

        y = np.ones((12, 16, 7))
        y[:, 0, 0] = 0.8
        y[:, 2, 1] = 0.0
        y[:, 2, 0] = 0.0
        u = y[:, :, 0].copy()
        margin, pairs, stat = labels(y, u)
        np.testing.assert_allclose(margin[:, 0], u[:, 0])
        np.testing.assert_allclose(margin[:, 1], 0.5)
        self.assertTrue(np.all(pairs == [1, 2]))
        self.assertEqual(stat["risk"], len(y))
        torch.set_num_threads(1)
        m = fit(np.ones((12, 81)), np.ones((12, 512)), margin, pairs, 42)
        self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))


if __name__ == "__main__":
    unittest.main()
