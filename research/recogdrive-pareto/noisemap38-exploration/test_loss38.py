import importlib.util
import unittest
import numpy as np

from loss38 import ARMS, Weights, choose, conditional_loss


class TestLoss38(unittest.TestCase):
    def test_quota_and_arm_isolation(self):
        y = np.ones((200, 12, 9))
        # rank1 safety and progress, rank2 comfort
        y[:, 8, 4] = 0.
        y[:, 9, [0, 3]] = .81
        y[:, 1, [0, 5]] = .80
        top = np.tile([2, 1], (len(y), 1))
        def run(arm):
            return choose(y, top, np.arange(len(y))+2**60, arm)
        j, a, h, w = run("C3")
        self.assertTrue((a == [1, 1, 1, 0]).all())
        self.assertTrue((np.sort(j[:, :2], 1) == [8,9]).all())
        self.assertTrue((j[:, 2] == 1).all())
        self.assertTrue((w[:, 2] == 1).all())
        for arm in ("C1", "C2", "C4", "C7", "C10", "C11", "C12"):
            parent, active, suffix, reason = run(arm)
            np.testing.assert_array_equal(j, parent)
            np.testing.assert_array_equal(a, active)
            np.testing.assert_array_equal(w, reason)
            self.assertTrue((~suffix | active).all())
        self.assertTrue((run("C6")[1] == a).all())
        self.assertGreater((run("C6")[0][:, 2] != 1).sum(), 10)
        self.assertTrue((run("C5")[1] == [1,0,1,0]).all())
        self.assertTrue((run("C5")[2] == [0,0,1,0]).all())
        self.assertFalse(run("C9")[1].any())
        self.assertTrue((run("C11")[2] != h).any())
        self.assertFalse(run("C7")[2].any())

    def test_no_failures(self):
        for arm in ARMS:
            _, active, suffix, _ = choose(np.ones((1,12,9)), np.array([[7,6]]), [1], arm)
            self.assertFalse((active | suffix).any())

    def test_lagged_weight(self):
        delta = np.array([[.05, -.70, .9, .05]])
        active = np.array([[True, True, True, False]])
        reason = np.array([[0, 0, 1, 2]])
        for arm in ARMS:
            w = Weights(arm)
            got = w(delta, active, reason)
            if arm in ("C1", "C2", "C10"):
                np.testing.assert_allclose(got, [[.30,-.30,.30,0.]])
            if arm == "C4":
                np.testing.assert_allclose(got, [[.075,-.30,.30,0.]])
            if arm == "C3":
                np.testing.assert_allclose(got, [[.05,-.70,.90,0.]])
            reload = Weights(arm, w.state())
            np.testing.assert_array_equal(w(delta, active, reason), reload(delta, active, reason))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_credit_mask_and_sign(self):
        import torch
        lp = torch.zeros((1,16,5), requires_grad=True)
        kl = torch.zeros_like(lp, requires_grad=True)
        r = torch.full((1,16), .9)
        active = torch.tensor([[True, True, True, False]])
        suffix = torch.tensor([[True, False, True, False]])
        loss, _ = conditional_loss(lp, kl, r, active, suffix, torch.tensor([[.45, -.3, 0., 0.]]))
        loss.backward()
        expectation = torch.full_like(lp, .1)
        expectation[:, 12] = torch.tensor([0., 0., 0., .45, .45])
        expectation[:, 13] = -.3
        expectation[:, 14] = 0
        torch.testing.assert_close(-lp.grad*16*120, expectation)
        self.assertTrue((kl.grad[:, 12:] == 0).all())


if __name__ == "__main__":
    unittest.main()
