import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch
import policy27 as p


class PolicyTest(unittest.TestCase):
    def test_losses(self):
        logits = torch.zeros(2,8,requires_grad=True)
        s = torch.zeros(2,3,8)
        s[0,0,0] = 1.
        s[0,:,1] = .95
        for arm in p.ARMS:
            loss = p.objective(logits,s,arm)
            grad = torch.autograd.grad(loss.sum(),logits)[0]
            self.assertEqual(int(grad[0].argmin()),0 if arm=="winner" else 1)
            if arm=="regret":
                self.assertEqual(float(loss[1].detach()),0)
                self.assertTrue(torch.allclose(loss,p.objective(logits,s+.2,arm)))
        extreme = (1000*torch.eye(8)[:2]).requires_grad_()
        loss = p.objective(extreme,s,"regret").sum()
        loss.backward()
        self.assertTrue(torch.isfinite(extreme.grad).all())
        self.assertGreater(extreme.grad[0,0],0)

    def test_redraw(self):
        y = np.ones((4,3,8,9),dtype="f")
        y[...,8] = np.arange(8)
        y[:,0,2,[0,1,7]] = 0
        z = np.full(4,2)
        out = p.outcome(y,z)
        for k in ("S","F","W","W90"):
            np.testing.assert_allclose(out[k],2/3)
        routes = {a:z for a in p.ARMS}
        routes["Dense4096"] = np.ones(4,dtype=int)
        r = p.result(y,np.array([0,0,0,1]),routes)
        self.assertAlmostEqual(r["vs_Dense4096"]["value"]["S"][0],-100/3,places=5)
        self.assertAlmostEqual(r["vs_Dense4096"]["regret"]["given_back"][0],100/3,places=5)

    def test_fit(self):
        class Camera:
            identity = "mock"
            def __getitem__(self,j):
                m = np.zeros((6,6,10,1024),dtype=np.float16)
                m[3] = j
                return m,None
        class Mock:
            ids = np.arange(4)
            w = np.ones(4,dtype="f")
            y = np.ones((4,3,8,9),dtype="f")
            y[...,8] = np.arange(8)
            y[:,:,0,[0,1,7]]=0
            def __len__(self):
                return 4
            def frames(self,i):
                return torch.ones((5,1536),dtype=torch.bfloat16),torch.zeros(24)
        tr = Mock()
        ds = p.Observations(tr.frames,tr.ids,Camera())
        self.assertEqual(float(ds[(2,0)][-1].mean()),2.)
        a = SimpleNamespace(arm="regret",workers=0,vision="current")
        cfg = dict(steps=2,batch=2,lr=.0002,seed=19,interval=1)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"trial"
            p.train(a,tr,tr,Camera(),cfg,torch.device("cpu"),dest)
            r = p.fit26.read(dest/"fit.json")
            self.assertEqual(len(r["history"]),2)
            ck = torch.load(dest/"best.pt",weights_only=True,map_location="cpu")
            self.assertEqual(ck["step"],max(r["history"],key=lambda t:t["S"])["step"])
            net = p.Request()
            net.load_state_dict(ck["net"])
            self.assertEqual(p.predict(net,ds,torch.device("cpu"),0).shape,(4,))


if __name__ == "__main__":
    unittest.main()
