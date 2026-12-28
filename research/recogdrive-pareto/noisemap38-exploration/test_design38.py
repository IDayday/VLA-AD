"""Resource-free invariants of the proposed conditional experiment."""
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import queue38 as q
from loss38 import ARMS, choose
from guide38 import coins

class Protocol(unittest.TestCase):
    def test_graph(self):
        jobs=list(q.jobs())
        self.assertEqual(len(jobs),303)
        seen=set()
        for j in jobs:
            self.assertNotIn(j.name,seen)
            self.assertTrue(set(j.needs)<=seen)
            seen.add(j.name)
        self.assertEqual(set(q.CORE+q.MORE),set(ARMS))
        self.assertEqual(sum(j.name.startswith("train-") for j in jobs),115)
        self.assertEqual(sum(j.name.startswith("extra-") for j in jobs),24)
        self.assertEqual(len({j.report for j in jobs if j.report}),291)

    def test_resume_and_publish(self):
        with TemporaryDirectory() as t,patch.dict(os.environ,OUT38=t):
            a=SimpleNamespace(workers=1,microbatch=1,role="device")
            never=Path(t)/"public/secret"
            with patch("queue38.subprocess.run",return_value=SimpleNamespace(returncode=0)) as run:
                with patch("builtins.print"):
                    self.assertEqual(q.worker(a),0)
                    self.assertEqual(q.worker(a),0)
                    a.role="cpu"
                    self.assertEqual(q.worker(a),0)
                self.assertEqual(run.call_count,303)
            never.touch()
            self.assertNotIn("secret",list(q.allowed()))
            self.assertEqual(len(list(q.allowed())),303+291)

    def test_core_controls(self):
        y=np.ones((16,12,9))
        y[:,8,[0,5]]=[.8,0.]
        y[:,9,[0,3]]=[.71,.5]
        y[:,10,[0,1]]=[0.,0.]
        def arm(a):
            return choose(y,np.tile([2,1],(16,1)),np.arange(16),a)
        ids,live,suffix,why=arm("C5")
        self.assertTrue((live==[True,False,True,False]).all())
        for a in ("C13","C14","C15","C16","C17"):
            k,m,s,w=arm(a)
            np.testing.assert_array_equal(k,ids)
            np.testing.assert_array_equal(m,live)
            np.testing.assert_array_equal(w,why)
            if a in ("C16","C17"):
                np.testing.assert_array_equal(s,suffix)
        self.assertFalse(arm("C13")[2].any())
        np.testing.assert_array_equal(arm("C14")[2],live)

    def test_shifted_gradient(self):
        # Two outcomes on each side. Importance correction must recover
        # native derivative for ANY fixed parent return and negative gaps.
        reward=np.array([.95,.81,.12,.47])
        p=np.array([.20,.30,.15,.35])
        q=p*np.array([1.5,1.5,.5,.5])
        statistic=np.array([1.,.5,-1.,-.2])
        score=statistic-p @ statistic
        def value(t):
            law=p*np.exp(t*statistic)
            return law @ reward / law.sum()
        expected=(value(1e-5)-value(-1.e-5))*5.e4
        for parent in (0.,.7,.95):
            g=q @ ((p/q)*(reward-parent)*score)
            self.assertAlmostEqual(g,expected,places=8)

    def test_guide_stream(self):
        a,u=coins([2**61+3,14,33],4)
        self.assertEqual(a.shape,(3,4))
        np.testing.assert_allclose(np.linalg.norm(u,axis=(2,3)),1.,atol=2.e-7)
        np.testing.assert_array_equal(coins([14],4)[1][0],u[1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch runtime")
    def test_tilt(self):
        import torch
        from guide38 import tilt
        u=torch.ones((3,8,3))
        d=torch.zeros_like(u)
        d[:,0,0]=1.
        pos=torch.tensor([False,True,False])
        v,w=tilt(u,d,pos,torch.tensor([True,True,False]))
        torch.testing.assert_close(w,torch.tensor([2.,2./3.,1.]))
        torch.testing.assert_close(v[:,0,0],torch.tensor([-1.,1.,1.]))
        torch.testing.assert_close(v.square().sum((1,2)),u.square().sum((1,2)))

if __name__=="__main__":
    unittest.main()
