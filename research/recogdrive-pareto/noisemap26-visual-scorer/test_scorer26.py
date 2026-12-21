"""Synthetic mixed-view experiments and round-trip training. No benchmark examples."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch
from test_scorer import small_data
from heads import Scorer
from model26 import ARMS,Scorer26
from panel26 import panel
from fit26 import (Frames26,fit,restore,validation,score,aggregate,token_masks,bind_manifest)


class Vision:
    def __getitem__(self,index):
        r = np.random.default_rng(int(index))
        return r.normal(size=(6,6,10,12)).astype('f2'),r.normal(size=(6,4)).astype('f')


class TestScorer(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(917)
        self.net = Scorer26(12,6,16,drop=0,hidden=24).eval()
        self.args = [torch.randn(2,9,24),torch.randn(2,24),torch.randn(2,16,8,3),
                     torch.randn(2,6,6,10,12),torch.randn(2,6,4)]

    def test_controls(self):
        x,e,p,v,t = self.args
        for arm in ARMS:
            q = self.net(*self.args,arm)
            swap_t = self.net(-x,e,p,v,t,arm)
            swap_history = self.net(x,e,p,torch.cat([-v[:,:3],v[:,3:]],1),t,arm)
            swap_side = self.net(x,e,p,torch.cat([v[:,:4],-v[:,4:]],1),t,arm)
            self.assertEqual(torch.equal(q,swap_t),arm in ("state","visual"))
            self.assertEqual(torch.equal(q,swap_history),arm in ("state","vlm","current"))
            self.assertEqual(torch.equal(q,swap_side),arm!="sides")
            self.assertEqual(torch.equal(q,self.net(x,e,p,-v,t,arm)),arm in ("state","vlm"))
        valid = torch.ones(2,9,dtype=torch.bool)
        valid[:,:3] = False
        alt = x.clone()
        alt[:,:3] = 123
        torch.testing.assert_close(self.net(*self.args,"history",valid),
                                   self.net(alt,e,p,v,t,"history",valid))
        with self.assertRaises(ValueError):
            self.net(*self.args,"vlm",~torch.ones_like(valid))

    def test_order_and_grads(self):
        x,e,p,v,t = self.args
        p.requires_grad_(True)
        logits = self.net(*self.args,"history")
        idx = torch.randperm(16)
        torch.testing.assert_close(logits[:,idx],self.net(x,e,p[:,idx],v,t,"history"),atol=2e-6,rtol=2e-5)
        logits.square().mean().backward()
        self.assertIsNone(p.grad)
        for layer in (self.net.language[1],self.net.vision[1],self.net.plan[0]):
            self.assertGreater(layer.weight.grad.abs().sum().item(),0.)

    def test_manifest(self):
        ids = np.arange(3)
        tokens = np.array(["a","b","c"])
        with TemporaryDirectory() as td:
            m = Path(td)/"manifest.npz"
            bind_manifest(m,ids[::-1],tokens[::-1])
            bind_manifest(m,ids,tokens)
            with self.assertRaises(AssertionError):
                bind_manifest(m,ids,tokens[::-1])
            mask = Path(td)/"mask.npz"
            np.savez(mask,row=ids,token=tokens,valid=np.ones((3,2800),dtype=bool))
            self.assertTrue(token_masks(mask,ids,tokens)[1].all())
            with self.assertRaises(AssertionError):
                token_masks(mask,ids,tokens[::-1])

    def test_fit_resume_compare(self):
        _,tr,va,_ = small_data()
        dev = torch.device("cpu")
        teacher = Scorer(width=16,layers=1)
        train,valid = Frames26(tr,Vision()),Frames26(va,Vision())
        cfg = dict(seed=19,lr=2e-4,steps=2,interval=1,batch=4,eval_batch=3)
        m = dict(net=dict(channels=12,views=6,width=16),cfg=cfg,arm="history")
        _,old = validation(teacher,None,Frames26(va),dev,3,0,True)
        with TemporaryDirectory() as td,redirect_stdout(io.StringIO()):
            root = Path(td)/"run"
            fit(train,valid,root,m,dev,0)
            fit(train,valid,root,m,dev,0,resume=True)
            net,best = restore(root,m,dev)
            with self.assertRaises(ValueError):
                restore(root,dict(m,arm="visual"),dev)
            s,raw = validation(net,"history",valid,dev,3,0)
            self.assertAlmostEqual(s,best["S"],places=5)
            r = score(raw,old)
            report = aggregate(dict(history=[r,r],parent=[score(old,old)]),va.logs)
            self.assertAlmostEqual(s,report["levels"]["history"]["S"][0],places=4)
            json.dumps(report,allow_nan=False)
            self.assertIn("history_minus_parent",report["deltas"])

    def test_panel_order(self):
        _,tr,_,_ = small_data()
        ids = np.array([2,0,4,7,1])
        plans = np.random.default_rng(1).normal(size=(len(ids),2,16,8,3))
        t = Scorer(width=16,layers=1).eval()
        v = Scorer26(12,6,16).eval()
        for net,arm in ((v,"history"),(t,None)):
            q,h = panel(tr.frames,ids,plans,net,"cpu",arm,Vision())
            self.assertEqual(q.shape,(10,16))
            self.assertEqual(h.shape,(10,16,6))
            q2,_ = panel(tr.frames,ids[::-1],plans[::-1].copy(),net,"cpu",arm,Vision())
            np.testing.assert_allclose(q.reshape(-1,2,16)[::-1],q2.reshape(-1,2,16),atol=1e-6)

    def test_native_dimensions(self):
        model = Scorer26(1024,4).eval()
        j,q,p = model.choose(torch.randn(1,2800,1536).bfloat16(),torch.randn(1,24),
            torch.randn(1,16,8,3),torch.randn(1,4,6,10,1024).half(),torch.randn(1,4,4),"history")
        self.assertEqual(p.shape,(1,16,6))
        self.assertEqual(j.item(),q.argmax(1).item())
