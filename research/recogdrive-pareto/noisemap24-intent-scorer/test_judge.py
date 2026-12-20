"""CPU fixtures. No benchmark data."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import numpy as np
import torch
from heads import Scorer,outputs
from scorer24 import ARMS,Judge,objective,prior,select_scores,leaders
from fit24 import fit,parse,PoolRows
from evaluate24 import Selector,metrics,prev
from test_scorer import TinyFrames,fixture


class JudgeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(65)
        self.teacher = Scorer(width=16,layers=1).eval()
        self.tokens = torch.randn(3,10,1536)
        self.ego = torch.randn(3,24)
        self.p = torch.randn(3,16,8,3)
        self.x = (self.tokens,self.ego,self.p)
        self.q,self.parts = prior(self.teacher,*self.x)

    def test_invariance_and_gradients(self):
        perm = torch.arange(16).reshape(8,2).flip(1).flatten()
        for arm in ARMS:
            net = Judge(arm,width=16,drop=0)
            out = net(*self.x,self.q,self.parts)
            torch.testing.assert_close(self.q,out["score"])
            y = torch.rand(3,16,9)
            initial = y.clone()
            sum(objective(out,y,torch.ones(3),arm).values()).backward()
            torch.testing.assert_close(initial,y)
            self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
            self.assertGreater(net.memory[1].weight.grad.abs().max().item(),0.)
            self.assertEqual(net.request.weight.grad is not None,arm in ("intent","id"))
            with torch.no_grad():
                net.out[-1].weight[0].normal_(0,.15)
            u = net(*self.x,self.q,self.parts)["score"]
            v = net(self.tokens,self.ego,self.p[:,perm],self.q[:,perm],self.parts[:,perm])["score"]
            torch.testing.assert_close(u[:,perm],v,rtol=2e-5,atol=2e-6)

    def test_local_winners_and_gap(self):
        idx = leaders(self.q)
        out = dict(score=1-self.q,base=self.q)
        retained = select_scores(out,"leaders")
        self.assertTrue(torch.equal(retained.reshape(3,8,2).argmax(2),idx%2))
        self.assertTrue((retained>=0).sum(1).eq(8).all())
        y = torch.full((3,16,9),.5)
        y[...,0] = self.q
        out.update(score=self.q,logit=self.q.logit(),aux=torch.zeros(3,16,5))
        loss = objective(out,y,torch.ones(3),"pair")
        self.assertEqual(loss["gaps"],0.)
        z = np.tile(np.arange(8).repeat(2),(3,1))
        yy = np.ones((3,16,9))
        yy[...,8] = z
        d = metrics({"base":self.q.numpy(),"x.leaders":retained.numpy()},yy,"base")
        self.assertNotIn("mae",d["x.leaders"])
        self.assertAlmostEqual(d["base"]["S"].mean(),1.)
        self.assertEqual(prev.audit.change(retained.numpy(),self.q.numpy(),
                            yy[...,0],z)["within_change"].sum(),0.)

    def test_train_reload_serve(self):
        p,y = fixture()
        ids = np.arange(len(p))
        train = PoolRows(TinyFrames(),ids[:8],ids[:8]//2,p[:8],y[:8])
        val = PoolRows(TinyFrames(),ids[8:],ids[8:]//2,p[8:],y[8:])
        fresh_train = PoolRows(TinyFrames(),ids[:8],ids[:8]//2,
                 p[:8,:2].transpose(0,2,1,3,4).reshape(8,16,8,3),
                 y[:8,:2].transpose(0,2,1,3).reshape(8,16,9))
        self.assertEqual(fresh_train[0,2][2].shape,(16,8,3))
        with TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            for tier,ds in (("pilot",train),("dense",fresh_train)):
                dest = Path(tmp)/tier
                cfg = parse([str(dest),"--tier",tier,"--arm","intent","--steps","3",
                    "--batch","4","--eval-batch","4","--interval","2","--workers","0","--width","16"])
                dev = torch.device("cpu")
                fit(cfg,(ds,val),self.teacher,"fake",dev)
                cfg.resume = True
                fit(cfg,(ds,val),self.teacher,"fake",dev)
                self.assertTrue(json.loads((dest/"fit.json").read_bytes())["complete"])
                with patch("evaluate24.frozen",return_value=(self.teacher,"fake")):
                    dec = Selector(dest,dev)
                dec.bind(self.tokens,self.ego)
                q,u,h = dec.options(self.p.numpy())
                np.testing.assert_allclose(q,self.q.numpy())
                z = np.tile(np.arange(8).repeat(2),(3,1))
                np.testing.assert_array_equal(dec.choose(None,self.p.numpy(),z),u.argmax(1))
                self.assertEqual(h.shape,(3,16))
                with self.assertRaises(AssertionError):
                    dec.choose(None,self.p.numpy(),z[:,::-1])

    def test_pool_and_paired_summary(self):
        import evaluate24 as ev
        import os, hashlib
        from types import SimpleNamespace
        from contextlib import ExitStack
        rng = np.random.default_rng(15)
        plans = rng.normal(size=(4,2,16,8,3)).astype("f")
        y = np.ones((4,2,16,9))
        y[...,8] = np.arange(8).repeat(2)
        y[...,3] = rng.random((4,2,16))
        y[...,0] = (5*y[...,3]+7)/12
        g = np.array([1,1,2,2])
        ci = prev.cache.ci_fn(g)
        teacher = self.teacher
        class Fake(Selector):
            def __init__(self,run,device):
                self.parent,self.teacher,self.device,self.signature = "prior",teacher,device,"sha"
                self.judge = Judge("intent",width=16).eval()
                with torch.no_grad():
                    self.judge.out[-1].weight[0].normal_()
        with TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(io.StringIO()):
            root = Path(tmp)
            a = SimpleNamespace(run=root/"new",other=[root/"control"],batch=2,device="cpu",p1=root)
            a.run.mkdir()
            (root/"prior").mkdir()
            path = root/"recovery/rebuilt"
            path.mkdir(parents=True)
            proof = dict(pool_sha256=hashlib.sha256(plans.tobytes()).hexdigest(),
                        labels_sha256=hashlib.sha256(y.tobytes()).hexdigest())
            (root/"runs.json").write_text(json.dumps(proof))
            np.savez(path/"labels.npz",pool=proof["pool_sha256"],row=np.arange(4),y=y)
            t,e = [torch.stack(x).repeat_interleave(2,0) for x in zip(*(TinyFrames()(r) for r in range(4)))]
            q = prior(teacher,t,e,torch.from_numpy(plans.reshape(8,16,8,3)))[0].numpy()
            stats = metrics({"prior":q},y.reshape(-1,16,9),"prior")["prior"]
            ref = ci({k:v.reshape(4,2) for k,v in stats.items()})
            (root/"prior/actual-16.json").write_text(json.dumps(dict(levels={"prior":ref})))
            stack.enter_context(patch.dict(os.environ,dict(OLD=tmp,FEATURE_LOCAL=tmp,NAV8=tmp)))
            stack.enter_context(patch.object(ev,"ROOT",root))
            stack.enter_context(patch.object(ev,"Selector",Fake))
            stack.enter_context(patch.object(ev,"Frames",return_value=TinyFrames()))
            stack.enter_context(patch.object(ev.rebuild,"previous",return_value=(np.arange(4),None,None,ci)))
            stack.enter_context(patch.object(ev.rebuild,"read_pool",return_value=(plans,None)))
            stack.enter_context(patch.object(ev.rebuild,"match"))
            stack.enter_context(patch.object(ev.base,"design",return_value=(g,None)))
            ev.pool(a)
            out = json.loads((a.run/"pool.json").read_bytes())
            self.assertIn("new_minus_control",out["differences"])
            self.assertEqual(out["switch"]["new.leaders_minus_prior"]["within_change"],[0.,0.,0.])

    def test_real_dimensions(self):
        t = torch.randn(1,2800,1536).bfloat16()
        s,p = self.ego[:1],self.p[:1]
        teacher = Scorer().eval()
        m = Judge("intent")
        q,b = prior(teacher,t,s,p)
        torch.testing.assert_close(q,outputs(teacher(t,s,p)[1])["formula"])
        o = m(t,s,p,q,b)
        self.assertEqual(o["score"].shape,(1,16))
        o["aux"].sum().backward()
        self.assertTrue(torch.isfinite(m.read.in_proj_weight.grad).all())


if __name__=="__main__":
    unittest.main()
