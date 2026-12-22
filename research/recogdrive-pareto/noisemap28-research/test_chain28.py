"""Independent Gaussian calculations for a fake D0 and an instrumented sharing module."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import math
import sys
import unittest

import torch
from torch import nn
from chain28 import sample,terms


class Head(nn.Module):
    def __init__(self,offset):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(offset))
        self.min_sampling_denoising_std = .04
        self.min_logprob_denoising_std = .1
        self.final_action_clip_value = 1.
        self.ddim_t = torch.tensor([80,60,40,20,0])

    def denorm_odo(self,v):
        return 2*v


class Chain(unittest.TestCase):
    def setUp(self):
        self.h = Head(.14)
        self.h.old_policy = Head(.11)
        self.h.eval()
        self.x = dict(last_hidden_state=torch.tensor([.1,-.3]))
        self.z = torch.arange(32).reshape(2,16).remainder(8).roll(3,1)
        self.eps = torch.randn(2,16,6,8,3,generator=torch.Generator().manual_seed(90))
        self.eps[0,0,-1,0,0] = 90
        self.active = None

        @contextmanager
        def bind(z):
            self.assertIsNone(self.active)
            self.active = z
            try:
                yield
            finally:
                self.active = None

        def apply(h,c,v,t,k):
            self.assertTrue(torch.equal(h.ddim_t[k],t))
            bias = (c + self.active/10 + k/20 + h.offset)[:,None,None]
            return v*.2+bias,((4-k).float()*.05)[:,None,None]

        mod = SimpleNamespace(context=lambda h,x:x["last_hidden_state"],
                              expanded=lambda c,n:c.repeat_interleave(n),bind=bind,apply=apply)
        take = patch.dict(sys.modules,sharing=mod)
        take.start()
        self.addCleanup(take.stop)

    def test_shape_law_and_gradient(self):
        chain,plans = sample(self.h,self.x,self.z,self.eps)
        self.assertEqual(chain.shape,(2,16,6,8,3))
        self.assertFalse(chain.requires_grad)
        self.assertGreater(chain[0,0,5,0,0],1)
        torch.testing.assert_close(plans,2*chain[:,:,5].clamp(-1,1))
        original = self.eps[:,:,0]
        expected = torch.zeros((2,16))
        grad = torch.zeros_like(expected)
        expected_kl = 0.
        for k in range(5):
            sigma = max(.04,(4-k)*.05)
            mu = .2*original+(self.x["last_hidden_state"][:,None]+self.z/10+k/20+.14)[:,:,None,None]
            noise = self.eps[:,:,k+1]
            original = mu+sigma*noise
            torch.testing.assert_close(chain[:,:,k+1],original)
            expected += (-.5*noise.square()-math.log(sigma*math.sqrt(2*math.pi))).sum((-1,-2))
            grad += noise.sum((-1,-2))/sigma
            expected_kl += .03**2/(2*sigma**2)/5
        chain.requires_grad_()
        values = terms(self.h,self.x,self.z,chain)
        torch.testing.assert_close(values["logp"],expected,atol=2e-4,rtol=1e-5)
        torch.testing.assert_close(values["kl"],torch.full_like(expected,expected_kl),atol=1e-6,rtol=1e-5)
        (values["logp"]+values["kl"]*0).sum().backward()
        torch.testing.assert_close(self.h.offset.grad,grad.sum(),atol=2e-3,rtol=1e-5)
        self.assertIsNone(self.h.old_policy.offset.grad)
        self.assertIsNone(chain.grad)
        self.assertIsNone(self.active)

    def test_permutation_and_kl(self):
        self.h.old_policy.offset.data.copy_(self.h.offset.data)
        ch,p = sample(self.h,self.x,self.z,self.eps)
        idx = torch.arange(15,-1,-1)
        z2 = self.z[:,idx]
        ch2,p2 = sample(self.h,self.x,z2,self.eps[:,idx])
        torch.testing.assert_close(ch[:,idx],ch2)
        torch.testing.assert_close(p[:,idx],p2)
        one,two = terms(self.h,self.x,self.z,ch),terms(self.h,self.x,z2,ch2)
        torch.testing.assert_close(one["logp"][:,idx],two["logp"])
        torch.testing.assert_close(two["kl"],torch.zeros_like(two["kl"]))

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            sample(self.h,self.x,self.z[:,0],self.eps)
        with self.assertRaises(ValueError):
            sample(self.h,self.x,self.z+1,self.eps)
        with torch.no_grad(),self.assertRaises(RuntimeError):
            terms(self.h,self.x,self.z,self.eps)
        self.h.train()
        with self.assertRaises(ValueError):
            sample(self.h,self.x,self.z,self.eps)


if __name__=="__main__":
    unittest.main()
