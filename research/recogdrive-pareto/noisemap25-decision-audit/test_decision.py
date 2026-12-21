"""No private features, no benchmark scores."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import numpy as np
import evaluate24
import scorer24
import fit24
from test_scorer import fixture, TinyFrames
from heads import Scorer
from judge25 import Judge, ARMS, TEMPERATURE, adapter, objective, regret
from inner25 import predict, report, BASE


class TestDecision(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(126)
        self.x = torch.randn(3,7,1536),torch.randn(3,24),torch.randn(3,16,8,3)
        self.q = torch.rand(3,16)
        self.parts = torch.rand(3,16,6)

    def test_teacher_and_controls(self):
        net = scorer24.Judge("flat",width=16).eval()
        net.out[-1].weight.data[0].normal_()
        orig = net(*self.x,self.q,self.parts)
        for arm in ("flat",*ARMS):
            m = Judge(arm,width=16).eval()
            m.load_state_dict(net.state_dict())
            pred = m(*self.x,self.q,self.parts)
            torch.testing.assert_close(pred["base"], self.q)
            if arm in ("flat","utility"):
                torch.testing.assert_close(orig,pred,rtol=0,atol=0)
            elif arm=="blind":
                alt = m(*self.x,1-self.q,1-self.parts)
                torch.testing.assert_close(alt["score"],pred["score"],rtol=0,atol=0)
            else:
                torch.testing.assert_close(pred["logit"], orig["logit"]-self.q.logit())
            truth = torch.rand(3,16,9)
            w = torch.rand(3)
            terms = objective(pred,truth,w,arm)
            extra = terms.pop("regret",None)
            torch.testing.assert_close(terms, scorer24.objective(pred,truth,w,"flat"))
            self.assertEqual(extra is not None,arm in ("utility","both"))

    def test_regret_gradient(self):
        q = self.q.requires_grad_()
        y = torch.rand_like(q,requires_grad=True)
        regret(q,y).sum().backward()
        p = (q/TEMPERATURE).softmax(1)
        torch.testing.assert_close(q.grad,p*((p*y).sum(1,keepdim=True)-y)/TEMPERATURE,
                                   rtol=1e-4,atol=2e-6)
        self.assertIsNone(y.grad)
        self.assertTrue(regret(q,torch.ones_like(q)).eq(0).all())

    def test_train_reload_predict(self):
        p,y = fixture()
        ids = np.arange(len(p))
        a = p[:8,:2].transpose(0,2,1,3,4).reshape(8,16,8,3)
        b = y[:8,:2].transpose(0,2,1,3).reshape(8,16,9)
        tr = fit24.PoolRows(TinyFrames(),ids[:8],ids[:8]//2,a,b)
        va = fit24.PoolRows(TinyFrames(),ids[8:],ids[8:]//2,p[8:],y[8:])
        teacher = Scorer(width=16,layers=1).eval()
        dev = torch.device("cpu")
        judges = {"flat":Judge("flat",width=16).eval()}
        with TemporaryDirectory() as tmp,adapter(),redirect_stdout(io.StringIO()):
            for arm in ARMS:
                dest = Path(tmp)/arm
                cfg = fit24.parse([str(dest),"--tier","dense","--arm",arm,"--steps","2",
                      "--interval","1","--batch","4","--eval-batch","3","--workers","0","--width","16"])
                fit24.fit(cfg,(tr,va),teacher,"fake",dev)
                cfg.resume = True
                fit24.fit(cfg,(tr,va),teacher,"fake",dev)
                with patch("evaluate24.frozen",return_value=(teacher,"fake")):
                    dec = evaluate24.Selector(dest,dev)
                dec.bind(*self.x[:2])
                _,u,_ = dec.options(self.x[2].numpy())
                self.assertTrue(np.isfinite(u).all())
                judges[arm] = dec.judge
            tab = predict(teacher,judges,va,dev,3)
            out = report({"19":tab},va.logs)
            for arm in ARMS:
                target = json.loads((Path(tmp)/arm/"fit.json").read_bytes())["best"]["S"]
                np.testing.assert_allclose(out["levels"][arm]["S"][0],target,atol=2e-5)
                np.testing.assert_allclose(tab[arm]["S"]-tab[BASE]["S"],
                                            tab[arm]["gained"]-tab[arm]["given_back"])
            self.assertIn("interaction",out["paired"])
        self.assertIs(fit24.Judge,scorer24.Judge)


if __name__=="__main__":
    unittest.main()
