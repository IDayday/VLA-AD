from pathlib import Path
import os
import sys
import json
import gzip
import tempfile
from unittest import TestCase, skipUnless
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"noisemap36-boundary"))
from recover37 import ARMS, trigger, streams, cached, prepare, path
from export37 import metrics, counters, export, left_out
from credit37 import allocation, coefficient
from queue37 import jobs
try:
    import torch
except ImportError:
    torch = None


def scene():
    p = np.ones((10, 9))
    p[:, 8] = np.repeat([1, 5], 5)
    p[[0, 5, 6, 7, 8], 0] = .70
    p[[0, 5, 6, 7, 8], 4] = 0.
    return dict(parent=p, plan=np.zeros((10,8,3)), z=p[:,8].astype(int), broad_sum=7.4, row=37)


def record():
    a = scene()
    picks = np.flatnonzero(trigger(a["parent"]))
    n = len(picks)
    rows = [(k, j) for j in range(len(ARMS)) for k in picks if j<2 or k==0 or (k==5 and j!=3)]
    slot, arm = np.array(rows).T
    aft = np.zeros((len(rows),40,5))
    aft[:,19,0] = .15
    r = a["parent"][slot].copy()
    r[arm==5, 0] = .95
    r[arm==5, 4] = 1.
    return dict(a, picks=picks, arm=arm, slot=slot, time=np.full(n,2.), lead=np.full(n,.3),
                kind=np.full(n,"TTC"), valid=np.arange(n)<3, usable=np.arange(n)<2,
                weak_time=np.arange(n)==1, gain=np.ones(n), time_cosine=np.zeros(n),
                replay_error=np.zeros(n), normal=np.tile([1.,0.], (n,1)), yaw=0.,
                tracked=np.zeros((n,40,5)), after=aft, child=np.zeros((len(rows),8,3)),
                scores=a["parent"][picks], result=r)


class Recovery(TestCase):
    def test_read_i(self):
        f = dict(arms=np.array(["X","I"]), top=np.array([6,1]))
        for src, target, suffix in [("pilot_plan","plans",(8,3)), ("pilot_chain","chain",(6,8,3)),
                                    ("pilot_scores","scores",(9,))]:
            f[src] = np.broadcast_to(np.arange(8).reshape(8,*([1]*len(suffix))), (8,*suffix))
            f[target] = np.broadcast_to((10+np.arange(16)).reshape(2,4,2,*([1]*len(suffix))),
                                        (2,4,2,*suffix))
        a = cached(f)
        for name in ("parent","plan","chain"):
            self.assertEqual(a[name].reshape(10,-1)[:,0].tolist(), [6,18,19,20,21,1,22,23,24,25])
        self.assertEqual(a["broad_sum"], 28)

    def test_leave_others_out(self):
        a = scene()
        self.assertEqual(left_out(a["parent"]).tolist(), ["isolated"]+["mixed"]*4+["persistent"]*5)
        self.assertEqual(trigger(a["parent"]).sum(), 5)
        self.assertTrue(trigger([.97,1,0,1,1,1,1,0,0]))
        self.assertFalse(trigger([.90,1,1,1,1,1,1,0,0]))

    def test_no_targeting_high_and_fill_unused(self):
        a = scene()
        a["parent"][:,:7] = 1.
        a.update(picks=np.array([], int), broad_sum=8.)
        out = {}
        self.assertEqual(counters(out, a), (0,0))
        self.assertEqual(out["rank1/base"]["all_high"], 1.)
        for tag in ("blind","uniform","repeat"):
            x = out["budget/"+tag+"/P"]
            self.assertEqual((x["active"],x["score16"],x["fresh"]), (0,16,4))
        with patch("panel36.private_row", return_value="dummy"), patch("numpy.load") as read:
            with patch("recover37.cached", return_value=a):
                self.assertIsNone(prepare(12, "A10", None)[1])

    def test_feedback_and_budget(self):
        f, sums = record(), {}
        self.assertEqual(counters(sums, f), (5, 19))
        expected = [0,0,0,0,0,1,0]
        data = sums["rank1/live/all"]
        self.assertEqual(data["strict"].tolist(), expected)
        self.assertEqual(data["local_fixed"].tolist(), expected)
        np.testing.assert_allclose(data["track_proj"], .15)
        self.assertNotIn("rank2/time", sums)
        self.assertEqual(sums["rank2/live/all"]["attempt"][3], 0)
        self.assertEqual(sums["rank2/roots/all"]["triggers"], 4)
        self.assertEqual(sums["budget/uniform/P"]["active"], 2)
        self.assertAlmostEqual(sums["budget/uniform/P"]["delta"], .50)
        np.testing.assert_allclose(sums["budget/uniform/P"]["coeff_abs"], [.5,2.,.4,.7])

    def test_competing_risk_and_group_scale(self):
        r = np.array([.70,1,1,.5,0.,1,1,0,2])
        t = np.array([.90,1,1,.5,1.,0,1,0,2])
        m = metrics(r,t,"TTC",2)
        self.assertTrue(m["reason_clear"])
        self.assertTrue(m["comfort_worse"])
        self.assertFalse(m["fixed"])
        self.assertFalse(m["strict"])
        np.testing.assert_allclose(coefficient([.7,.97],[.9,.98]),[.20,.01])
        np.testing.assert_allclose(coefficient([.7,.97,1],[.9,.98,1],"std"),[1,1,0])
        self.assertLess(coefficient(.7,.4,"cap"),0)

    def test_seed_and_allocation(self):
        eps, axis = streams(999)
        np.testing.assert_allclose(np.linalg.norm(axis,axis=(1,2)), 1., atol=1e-6)
        np.testing.assert_array_equal(streams(999)[0], eps)
        for i in range(64):
            mask = ((i >> np.arange(6)) % 2).astype(bool).reshape(2,3)
            for mode in ("uniform","blind","repeat"):
                x = allocation(mask, i, mode)
                self.assertTrue((~x|mask).all())
                self.assertLessEqual(x.sum(),4)
                if mode == "uniform":
                    np.testing.assert_array_equal(x.sum(1),np.minimum(2,mask.sum(1)))

    def test_jobs_and_export(self):
        tasks = list(jobs("cpu",1)) + list(jobs("device",1))
        self.assertEqual(len(set(t[0] for t in tasks)),36)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,OUT37=tmp), \
                patch("panel36.read",return_value={}), \
                patch("panel36.task_rows",return_value=([37,38],[6,6])):
            def put(file, payload):
                file.parent.mkdir(parents=True)
                with gzip.open(file,"wt") as g:
                    json.dump(payload,g,allow_nan=False)
            with patch.dict(sys.modules,{"engine34":NS(put=put)}):
                for row in (37,38):
                    loc = path("A10",row)
                    loc.parent.mkdir(parents=True,exist_ok=True)
                    np.savez(loc, **record())
                export("A10","rep",1)
            with gzip.open(Path(tmp)/"public/counts/A10-rep-1.json.gz","rt") as g:
                d = json.load(g)
            self.assertEqual((d["rows"],d["retries"],len(d["by_log"])), (2,38,1))
            self.assertEqual(d["by_log"][0]["sums"]["rank1/live/all"]["attempt"],[2]*7)
            self.assertNotIn("child_chain",json.dumps(d))

    @skipUnless(torch is not None, "requires PyTorch")
    def test_pair_gradient(self):
        from credit37 import auxiliary
        x = torch.zeros((1,4,2), requires_grad=True)
        g = torch.tensor([[.20,.01,-.10,1.]])
        mask = torch.tensor([[True,True,True,False]])
        auxiliary(x,x.detach().clone(),g,mask).backward()
        torch.testing.assert_close(x.grad[0,:,1],-g[0]*mask[0]/4)
        torch.testing.assert_close(x.grad[0,:,0],-x.grad[0,:,1])

    @skipUnless(torch is not None, "requires PyTorch")
    def test_nonzero_parent(self):
        from contextlib import nullcontext
        from recover37 import probe
        class Tail:
            h, context, requests = None, None, None
            v4 = torch.full((1,8,3), 2.)
            v5 = torch.full_like(v4, 11.)
            sigma = .25
            def __call__(self, a, b):
                return a.square()+b
        def step(h,c,v,k):
            return NS(loc=v.square(),scale=torch.ones_like(v))
        with patch.dict(sys.modules, {"sharing":NS(bind=lambda _:nullcontext())}), \
                patch("physical36._step",step), torch.no_grad():
            last,p,w = probe(Tail(),torch.tensor([2.]),torch.tensor([[1.,0.]]),0.)
            torch.testing.assert_close(last, torch.full_like(last,7.))
            torch.testing.assert_close(p.nominal, Tail.v5)
            self.assertAlmostEqual(p.direction[0,3,0].item(),1.)
            self.assertAlmostEqual(w.direction[0,7,0].item(),1.)
            self.assertAlmostEqual(p.gain[0].item(),1.)
