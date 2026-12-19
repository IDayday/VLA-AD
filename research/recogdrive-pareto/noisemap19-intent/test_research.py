"""CPU regressions on public aggregates and analytical or synthetic examples."""
from pathlib import Path
import json
import math
import tempfile
import unittest
import numpy as np

import audit_anchors as anchors
import audit_returns
import reanalyse
import signal_probe as probe


class ResearchTests(unittest.TestCase):
    def test_aggregate(self):
        with Path(__file__).with_name("derived.json").open() as f:
            self.assertEqual(reanalyse.compute(), json.load(f))

    def test_gaussian(self):
        g = reanalyse.gaussian_upper
        self.assertEqual(g(0,.1),0)
        self.assertEqual(g(1,.1),1)
        self.assertAlmostEqual(g(.05,0),.05)
        self.assertGreater(g(.2,.05), (g(.1,.05)+g(.3,.05))/2)
        for k in (2,4,8,16):
            r = probe.resolution(k,.05)
            self.assertAlmostEqual(g(1/k,r["required_rho"]),.8,places=6)
        with self.assertRaises(ValueError):
            g(-.5,.01)

    def test_binary_law_and_information(self):
        p, b = .3,.02
        for w in [2*b,2*p*(1-p)+2*b*b,.6]:
            null = probe.pair_probs(p,0.001,w,1)
            null[:2] = w/2
            for sign in (-1,1):
                q = probe.pair_probs(p,b,w,sign)
                self.assertAlmostEqual(q.sum(),1)
                self.assertAlmostEqual(q[0]+q[2],p+b*sign)
                self.assertAlmostEqual(q[1]+q[2],p-b*sign)
                self.assertAlmostEqual(q[0]+q[1],w)
                self.assertAlmostEqual(sum((q[:2]-null[:2])**2/null[:2]),4*b*b/w)
        with self.assertRaises(ValueError):
            probe.pair_probs(.3,.02,.001,1)

    def test_sign_kl(self):
        for a in np.linspace(.001,1,100):
            self.assertLessEqual(probe.kl_sign(a), a*a*math.log(2)+1e-12)
            self.assertGreater(2*probe.kl_sign(.9*a),probe.kl_sign(a))

    def test_coupling(self):
        rng = np.random.default_rng(82)
        x = rng.normal(size=(100000,5))
        v = np.array([1,0,0,0,0])
        u = rng.random(len(x))
        np.testing.assert_array_equal(probe.reflect(x,v,0,u), x)
        y = probe.reflect(x,v,.5,u)
        np.testing.assert_array_equal(y[:,1:],x[:,1:])
        self.assertAlmostEqual(np.sign(y[:,0]).mean(),.5,delta=.012)
        self.assertAlmostEqual(np.mean(((y-x)**2).sum(-1)),1.,delta=.035)

    def test_synthetic(self):
        a = probe.simulate(.3,.02,.04,64,256,4000,82)
        b = probe.simulate(.3,.02,.4208,64,256,4000,82)
        self.assertGreater(a["success"],.84)
        self.assertLess(b["success"],.16)

    def test_private_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"events").mkdir()
            (d/"samples.json").write_text(json.dumps(dict(natural=[dict(idx=8)],turn=[dict(idx=9)])))
            records = [dict(idx=8,n=[3,1],F=[1,1,1,1],corridor=[4,4,4,5]),dict(idx=9,valid=0)]
            (d/"events/00.json").write_text(json.dumps(records))
            p = np.zeros((4,8,3))
            p[:,:,0] = np.array([2,4,6,8])[:,None]*np.arange(1,9)[None]/8
            np.savez(d/"library.npz",**{"8":p,"n8":[3,1],"9":np.zeros((0,8,3)),"n9":[0,0]})
            r = anchors.audit(d,check=False)
            self.assertEqual(r["natural"]["cross_only"],1)
            self.assertEqual(r["natural"]["nav_spacing_2.0_near_mid"],1)
            self.assertEqual(r["natural"]["union_spacing_1.0_ge5"],0)
            self.assertEqual(r["turn"]["union_distinct"],0)
            with self.assertRaises(ValueError):
                anchors.audit(d)

    def test_return_cells(self):
        keys = ["base", "arm_0", "arm_1", "arm_2"]
        data = np.ones((2,4,4,7))
        data[0,:,0,[0,1]] = 0
        data[1,:,2:,[0,4]] = 0
        q, delta = audit_returns.describe(data, keys, "arm_@")
        self.assertEqual(q["cells"]["fail_pass"]["count"],12)
        self.assertEqual(q["cells"]["pass_fail"]["count"],8)
        self.assertAlmostEqual(q["PDMS_points"],100/6)
        self.assertEqual(q["new_subscore_failures_overlapping"]["TTC"],8)
        self.assertEqual(delta.shape,(2,3))

    def test_spacing(self):
        self.assertEqual(anchors.separated([0,2.2,1,.9,1.95,1.96],1),[0.,1.,2.2])
        with self.assertRaises(ValueError):
            anchors.separated([2,4],0)


if __name__ == "__main__":
    unittest.main()
