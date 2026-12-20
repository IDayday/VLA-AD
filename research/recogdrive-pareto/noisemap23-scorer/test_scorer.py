"""Real PyTorch gradients, fits and deployment on synthetic tensors. No benchmark scores."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import json
import numpy as np
import torch
from heads import Scorer, losses, outputs, weights_for_readout, combine, objective
from records import Rows, StepBatches, slots, Frames
from learn23 import train,parse
from eval23 import Decision,live


class TinyFrames:
    def __call__(self,r):
        g = torch.Generator().manual_seed(int(r))
        return torch.randn(7,1536,generator=g).bfloat16(),torch.randn(24,generator=g)


class StubBank:
    def indices(self,r,n,seed):
        return r*n+np.arange(n)

    def sample(self,r,n,seed):
        return np.zeros((n,8,3),"f"),np.ones((n,7),"f")


def fixture(n=12):
    rng = np.random.default_rng(813)
    p = rng.normal(size=(n,3,8,8,3)).astype("f")
    y = np.ones((n,3,8,9))
    y[...,8] = np.arange(8)
    y[...,3] = rng.uniform(size=(n,3,8))
    y[...,0] = (5*y[...,3]+7)/12
    y[::2,0,0,[0,1,7]] = 0.
    return p,y


def small_data():
    p,y = fixture()
    ids = np.arange(len(p))
    frames = TinyFrames()
    return (Rows(frames,ids,ids//2,store=StubBank()),
            Rows(frames,ids[:8],ids[:8]//2,p[:8],y[:8],StubBank()),
            Rows(frames,ids[8:],ids[8:]//2,p[8:],y[8:]),live.FROZEN)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(98)

    def test_gradient_permutation_and_isolation(self):
        net = Scorer(width=16,layers=2,channels=11,drop=0.)
        t,s = torch.randn(3,13,11),torch.randn(3,24)
        p = torch.randn(3,16,8,3,requires_grad=True)
        bank = torch.randn(3,9,8,3)
        v,q,_ = net(t,s,p,bank)
        perm = torch.randperm(16)
        v2,q2,_ = net(t,s,p[:,perm],bank*17)
        torch.testing.assert_close(q[:,perm],q2,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(v,v2)
        torch.testing.assert_close(net(t,s,10*p)[0],v)
        q.sum().backward()
        self.assertIsNone(p.grad)
        self.assertIsNone(net.intent.weight.grad)
        self.assertGreater(net.project[-1].weight.grad.abs().sum(),0)
        self.assertGreater(net.geometry[0].weight.grad.abs().sum(),0)
        check = Scorer(memory="mean",width=16,layers=2,channels=11,drop=0.)
        torch.testing.assert_close(check(t,s,p)[1],check(t.mean(1,keepdim=True),s,p)[1])
        check.memory = "state"
        torch.testing.assert_close(check(t,s,p)[1],check(t*123,s,p)[1])

    def test_group_mean_identity(self):
        z = torch.arange(8).repeat_interleave(2)[None].repeat(3,1)
        u,v = torch.rand(3,16),torch.rand(3,8)
        a = weights_for_readout(u,v,z,1.).reshape(3,8,2)
        torch.testing.assert_close(a.mean(2),v)
        torch.testing.assert_close(a.diff(dim=2),u.reshape(3,8,2).diff(dim=2))
        torch.testing.assert_close(weights_for_readout(u,v,z,0),u)
        # The expectation of a product is not generally the product of expectations.
        y = torch.ones((2,6))
        y[0,0],y[1,1] = 0.,0.
        self.assertEqual(float(combine(y).mean()),0.)
        self.assertEqual(float(combine(y.mean(0))),.25)

    def test_doses(self):
        s = list(StepBatches(21,11,8,71,0,1))
        l = list(StepBatches(21,11,8,71,0,2))
        r = list(StepBatches(21,11,8,71,1,2))
        self.assertEqual(s,[a+b for a,b in zip(l,r)])
        self.assertEqual(s[3:],list(StepBatches(21,11,8,71,0,1,3)))
        p,y = fixture()
        ids = np.arange(len(p))
        ds = Rows(TinyFrames(),ids,ids//2,p,y,StubBank())
        for j in range(3):
            sample = ds[(0,j)]
            np.testing.assert_allclose(sample["value"],y[0,:,:,0].mean(0),atol=1e-6)
            np.testing.assert_allclose(sample["label"],y[0][slots(0,j,19)][...,:7],atol=1e-6)
        self.assertTrue((np.bincount(np.concatenate([slots(0,j,19)[0] for j in range(3)]))==16).all())

    def test_checkpoint_and_serve(self):
        with TemporaryDirectory() as t:
            cfg = parse([str(Path(t)/"test"),"--source","wide","--pre-steps","1","--steps","3",
                         "--interval","2","--batch","4","--eval-batch","4","--workers","0",
                         "--mixed","--width","16","--layers","1","--recipe","both"])
            dev = torch.device("cpu")
            train(cfg,small_data(),dev)
            cfg.resume = True
            train(cfg,small_data(),dev)
            report = json.loads((cfg.dest/"fit.json").read_bytes())
            dose = json.loads((cfg.dest/"dose.json").read_bytes())
            self.assertEqual(dose["pre"]["unique_bank_rows"],64)
            self.assertEqual(dose["main"]["unique_bank_rows"],128)
            self.assertEqual(dose["main"]["d0_q_exposures"],192)
            self.assertTrue(report["complete"])
            self.assertEqual(len(report["history"]),3)
            self.assertNotIn("V",report["history"][0]["train"])
            self.assertIn("bank",report["history"][-1]["train"])
            tokens,state = TinyFrames()(0)
            p0 = torch.randn(16,8,3).numpy()
            for k in (1,16):
                h = Decision(cfg.dest,k,dev).bind(tokens[None],state[None])
                calls = []
                def decode(i,z):
                    calls.append(z)
                    return p0[i]
                plan,z,_,j = live.select_plan(np.ones((1,1760)),h,k,decode)
                self.assertEqual(len(calls),k)
                np.testing.assert_array_equal(plan,p0[j])
                self.assertEqual(z,calls[j])

    def test_cached_selector(self):
        import cached23
        with TemporaryDirectory() as t:
            cfg = parse([str(Path(t)/"sel"),"--steps","1","--batch","4",
                         "--eval-batch","4","--workers","0","--width","16","--layers","1"])
            dev = torch.device("cpu")
            train(cfg,small_data(),dev)
            pair = tuple(Decision(cfg.dest,k,dev) for k in (1,16))
            p,y = fixture(8)
            rows = np.arange(8)
            pi = np.full((8,8),1./8)
            data = (None,np.tile(p,(1,11,1,1,1))[:,:32],pi,{"D0":rows},
                    np.tile(y,(1,16,1,1)),rows//2,None)
            with mock.patch.object(cached23.rebuild.op,"ARMS",()), mock.patch.object(cached23.cache,"REPS",2):
                d = cached23.compare(data,{},{"sel":pair},TinyFrames(),rows,3)
            json.dumps(d,allow_nan=False)
            self.assertIn("sel.swap",d["one"]["levels"])
            self.assertIn("within_loss",d["pool16"]["levels"]["sel"])
            self.assertAlmostEqual(d["pool16"]["levels"]["sel"]["S"][0]+
                d["pool16"]["levels"]["sel"]["regret"][0],
                d["pool16"]["levels"]["sel.swap"]["S"][0]+
                d["pool16"]["levels"]["sel.swap"]["regret"][0])

    def test_chain_fractional_labels(self):
        # Identical inputs with correlated outcomes. Includes half NC.
        y = torch.tensor([[[0.,0.,1.,1.,0.,1.,1.],
                           [0.,.5,1.,1.,1.,0.,1.],
                           [0.,1.,0.,1.,0.,1.,0.],
                           [0.,1.,1.,0.,0.,1.,0.]]],dtype=torch.float64)
        y[...,0] = combine(y[...,1:])
        n,d = y[0,:,1],y[0,:,2]
        gate = n*d
        utility = (y[0,:,3:6]*gate[:,None]).sum(0)/gate.sum()
        cond = torch.cat((n.mean()[None],(gate.sum()/n.sum())[None],utility,y[...,6].mean()[None]))
        torch.testing.assert_close(combine(cond),y[...,0].mean())
        self.assertGreater(abs(combine(y[...,1:].mean((0,1)))-y[...,0].mean()).item(),.01)
        logits = torch.cat((torch.zeros(1),cond.logit())).requires_grad_()
        objective(logits.expand_as(y),y,"chain").sum().backward()
        self.assertLess(logits.grad.abs().max().item(),1e-6)
        failed = y[:,:1]
        zero = torch.zeros_like(failed,requires_grad=True)
        objective(zero,failed,"chain").sum().backward()
        self.assertEqual(zero.grad[...,2:6].abs().sum().item(),0.)

    def test_opportunity(self):
        from eval23 import opportunity
        y = np.zeros((3,6,9))
        y[...,0] = [[.2,.3,.4,.6,.95,.1],[.1,.7,0,0,0,0],[.94,.99,.9,.5,.6,.8]]
        y[0,3,7] = 1.
        d = opportunity({"s":np.tile(-np.arange(6),(3,1))},y,np.zeros((3,6),int))["s"]
        np.testing.assert_allclose(d["forced_W_cost"],[.35,0,0])
        np.testing.assert_allclose(d["missed90_loss"],[.75,0,0])
        np.testing.assert_allclose(d["no90_loss"],[0,.6,0])
        np.testing.assert_allclose(d["already90_loss"],[0,0,.05])
        self.assertEqual(d["missed_top4"].sum(),1)

    def test_full_size(self):
        net = Scorer()
        v,q,_ = net(torch.randn(1,2800,1536).bfloat16(),torch.randn(1,24),torch.randn(1,16,8,3))
        self.assertEqual(q.shape,(1,16,7))
        self.assertEqual(v.shape,(1,8))
        (v.sum()+q.sum()).backward()
        self.assertTrue(torch.isfinite(net.project[-1].weight.grad).all())

    def test_all_losses(self):
        model = Scorer(width=16,layers=1)
        data = small_data()
        for recipe in ("ga","parts","both","scalar","chain"):
            for ds in data[:2]:
                batch = next(iter(torch.utils.data.DataLoader(ds,batch_size=4)))
                batch["label"][:,0,1] = .5
                before = batch["label"].clone()
                model.zero_grad()
                sum(losses(model,batch,recipe).values()).backward()
                torch.testing.assert_close(before,batch["label"])
                self.assertTrue(torch.isfinite(model.geometry[0].weight.grad).all())

    def test_features(self):
        a = Frames.__new__(Frames)
        a.n = 1
        a.state = np.arange(24,dtype="f")[None]
        v = torch.randn(1,11,3).bfloat16()
        a.vision = v.view(torch.int16).numpy().view(np.uint16)
        t,s = a(0)
        torch.testing.assert_close(v[0],t)
        np.testing.assert_array_equal(s,np.r_[0:12,16:24,12:16])


if __name__=="__main__":
    unittest.main()
