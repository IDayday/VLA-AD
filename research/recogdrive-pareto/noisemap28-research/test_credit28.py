"""Analytic gradients, enumeration of independent draws, and failure controls."""
import itertools
import unittest

import torch

from credit28 import iid, stratified


D = torch.float64


def leaf(x):
    return torch.tensor(x, dtype=D, requires_grad=True)


def state():
    return leaf([.4, 1.0, -.2, .1, -.7, .6, -.8, .3]), leaf([-.9, .5])


def true_gradients(l, t):
    # Two Bernoulli generators with reward equal to the bit. Other generators
    # have constant rewards. Both score functions are evaluated at current theta.
    p, b = l.detach().softmax(0), t.detach().sigmoid()
    q = torch.cat((b, torch.arange(1, 7, dtype=D) / 10))
    return p @ q, -p * (q - p @ q), -p[:2] * b * (1 - b)


class Credit(unittest.TestCase):
    def test_fixed_rollouts(self):
        l = leaf([[.4, 1., -.2, .1, -.7, .6, -.8, .3]])
        lp = leaf([[[-1., -2.]] * 8])
        r = leaf([[[-.5, .25], [.6, .6]] + [[0., 0.]] * 6])
        out = stratified(l, lp, r)
        dl, dp, dr = torch.autograd.grad(out["loss"], (l, lp, r), allow_unused=True)
        p, q = l.detach().softmax(-1), r.detach().mean(-1)
        torch.testing.assert_close(dl, -p * (q - (p*q).sum()))
        torch.testing.assert_close(dp, -p[..., None] * (r.detach()-r.detach().flip(-1)) / 2)
        self.assertIsNone(dr)
        self.assertFalse(out["expected"].requires_grad)
        self.assertEqual(dp[0, 1].abs().sum().item(), 0)
        pooled = stratified(l, lp, r, within=0)
        torch.testing.assert_close(pooled["baseline"], (r.detach().sum()-r.detach())/15)
        self.assertNotEqual(pooled["advantage"][0, 1, 0].item(), 0)

    def test_enumerate_stratified(self):
        # All 16 possible four-bit observations in the two stochastic requests.
        bits = torch.tensor(list(itertools.product([0, 1], repeat=4)), dtype=D).reshape(-1, 2, 2)
        r = torch.cat((bits, (torch.arange(1, 7, dtype=D)/10)[None, :, None].expand(16, 6, 2)), 1)
        for a in (0., 1., .35, torch.linspace(0,1,8,dtype=D).expand(16,8)):
            l, t = state()
            v, route, chain = true_gradients(l, t)
            log_bits = torch.distributions.Bernoulli(logits=t[:, None]).log_prob(bits)
            probs = log_bits.detach().sum((1,2)).exp()
            got = [torch.zeros_like(l), torch.zeros_like(t)]
            expected = 0.
            for j, w in enumerate(probs):
                lp = torch.cat((log_bits[j:j+1], torch.zeros_like(r[j:j+1,2:])), 1)
                out = stratified(l[None], lp, r[j:j+1],
                                 within=a[j:j+1] if torch.is_tensor(a) else a)
                gs = torch.autograd.grad(out["loss"], (l,t), retain_graph=True)
                got = [g + w*h for g,h in zip(got,gs)]
                expected += w*out["expected"]
            for est, truth in zip([expected,*got],[v,route,chain]):
                torch.testing.assert_close(est, truth, atol=1e-12, rtol=0)

    def test_enumerate_iid(self):
        # G=2, ten possible (request, outcome) events, exact product distribution.
        l, t = state()
        v, route, chain = true_gradients(l, t)
        classes = torch.tensor([0,0,1,1,2,3,4,5,6,7])
        rewards = torch.tensor([0,1,0,1,.1,.2,.3,.4,.5,.6],dtype=D)
        bits = torch.distributions.Bernoulli(logits=t.repeat_interleave(2))
        lp = torch.cat((bits.log_prob(rewards[:4]),torch.zeros(6,dtype=D)))
        probs = l.detach().softmax(0)[classes] * lp.detach().exp()
        pairs = torch.cartesian_prod(torch.arange(10),torch.arange(10))
        expected, dl, dt = 0., torch.zeros_like(l), torch.zeros_like(t)
        for ix in pairs:
            weight = probs[ix].prod()
            out = iid(l[None], classes[ix][None], lp[ix][None], rewards[ix][None])
            a,b = torch.autograd.grad(out["loss"],(l,t),retain_graph=True)
            dl += weight*a
            dt += weight*b
            expected += weight*out["expected"]
        for est, truth in zip([expected,dl,dt],[v,route,chain]):
            torch.testing.assert_close(est, truth, atol=1e-12, rtol=0)

    def test_shared_sibling_is_biased(self):
        # If both samples use the exact same key, execution gradients vanish
        # even when the Bernoulli action has a nonzero derivative.
        l,t = state()
        r = torch.ones((1,8,2),dtype=D)
        lp = t[0].sigmoid().log().expand_as(r)
        out = stratified(l[None],lp,r)
        self.assertEqual(torch.autograd.grad(out["execution_loss"],t)[0][0].item(),0)
        self.assertGreater(abs(true_gradients(l,t)[2][0].item()),.01)

    def test_contracts(self):
        l = torch.zeros(2,8)
        r = torch.ones(2,8,2)
        for invalid in (-.2, float("nan"), 1.2, torch.ones(8), leaf(.5)):
            with self.assertRaises(ValueError):
                stratified(l,r,r,within=invalid)
        with self.assertRaises(ValueError):
            stratified(l,r,r*float("nan"))
        with self.assertRaises(ValueError):
            stratified(l,r.flatten(1),r.flatten(1))
        with self.assertRaises(ValueError):
            iid(l,torch.full((2,16),8),r.flatten(1),r.flatten(1))
        requests = torch.arange(8).repeat(2,2)
        out = iid(l.half(),requests,r.flatten(1).half(),r.flatten(1))
        self.assertEqual(out["loss"].dtype,torch.float32)
        self.assertEqual(out["loss"].item(),0.)


if __name__ == "__main__":
    unittest.main()
