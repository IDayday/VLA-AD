import unittest
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
import torch
from torch import nn
import joint28 as j
import long28 as l


class Checks(unittest.TestCase):
    def test_stream(self):
        logits = torch.randn(5,8)
        keys = [37,38,39,40,41]
        z,e = j.draws(logits,keys,"iid")
        z2,e2 = j.draws(logits[2:],keys[2:],"iid")
        self.assertTrue(torch.equal(z[2:],z2) and torch.equal(e[2:],e2))
        self.assertTrue(torch.equal(j.draws(logits,keys,"global")[1],e))
        self.assertFalse(torch.equal(e[:,0],e[:,1]))
        self.assertEqual(j.rate(0,26600),.0001)
        self.assertAlmostEqual(j.rate(26599,26600),.00001)
        self.assertEqual(l.ramp(5),.05)

    def test_projection_and_gradient(self):
        hist = j.History()
        self.assertEqual(hist.value(),.5)
        g = torch.tensor([1.,2.],requires_grad=True)
        m = j.projected(g[0],2*g[1],(g,))
        hist.update(m)
        self.assertAlmostEqual(hist.value(),.2)
        self.assertIsNone(g.grad)
        logits = torch.randn(2,8,requires_grad=True)
        z,_ = j.draws(logits,[13,14],"blend")
        table = torch.rand(2,16)
        stats = dict(logp=torch.randn(2,16,2)@g,kl=torch.zeros_like(table))
        results = [j.loss(a,logits,logits.detach(),z,stats,table,.2,(g,))
                   for a in ("global","local","blend")]
        self.assertTrue(torch.equal(results[0]["expected"],results[2]["expected"]))
        torch.testing.assert_close(results[2]["advantage"],
            .8*results[0]["advantage"]+.2*results[1]["advantage"])
        with self.assertRaises(ValueError):
            j.loss("local",logits,logits,z.flip(1),stats,table,0.)
        results[2]["loss"].backward()
        self.assertGreater(float(g.grad.abs().max()),0)
        self.assertGreater(float(logits.grad.abs().max()),0)

    def test_pipeline_contract(self):
        def route(a,x):
            return a.action_head.route(torch.zeros((2,27)))
        def sample(h,x,z,noise):
            return noise, noise[:,:,-1]
        def terms(h,x,z,c):
            return dict(logp=h.weight*c[:,:,0,0,0],kl=h.weight.square().expand_as(z))
        def shared(h,x,z,noise):
            return sample(h,x,z,noise)
        def native_terms(h,x,z,c,t):
            return h.weight*c[:,:,0,0,0],h.weight.square().mean(),h.weight.square().mean()
        def objective(h,p,s):
            return s[...,0].flatten(),None,None
        class Pipe:
            def take(self,i):
                d = dict(last_hidden_state=torch.zeros(2,2,3),
                         history_trajectory=torch.zeros(2,4,3),
                         high_command_one_hot=torch.zeros(2,4), status_feature=torch.zeros(2,8))
                return None,None,[SimpleNamespace(result=lambda timeout:d)]*2
            def post(self,k,p,*args):
                return [p]
            def join(self,pre,posts,ids):
                s = torch.ones(4,16,9)
                s[:,:,3] = torch.cat(posts)[:,:,0,0].sigmoid()
                s[:,:,0] = (5*s[:,:,3]+7)/12
                return s
        modules = dict(parity=SimpleNamespace(device=lambda x:x),
                       sharing=SimpleNamespace(sample=shared),
                       grading=SimpleNamespace(terms=native_terms,objective=objective),
                       intent_model=SimpleNamespace(route=route))
        with patch.dict(sys.modules,modules), patch.object(l.chain28,"sample",sample), \
                patch.object(l.chain28,"terms",terms):
            for arm in l.ARMS:
                h = nn.Linear(1,1,bias=False)
                h.route = nn.Linear(27,8)
                h.old_policy = SimpleNamespace(route=h.route)
                a = SimpleNamespace(action_head=h)
                stats = l.four(a,Pipe(),0,np.arange(4),arm,.5,0,[h.weight])
                self.assertEqual(len(stats),len(l.FIELDS))
                self.assertTrue(torch.isfinite(stats).all())
                self.assertGreater(h.weight.grad.abs().sum(),0)
                if arm not in ("fixed","native"):
                    self.assertGreater(h.route.bias.grad.abs().sum(),0)


if __name__=="__main__":
    unittest.main()
