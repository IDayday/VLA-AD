import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import native
import ties


class Audit(unittest.TestCase):
    def test_prior_value_requires_class_only_when_no_shared_best_class(self):
        score = np.array([[1.,.875],[.875,1.]])
        np.testing.assert_allclose(ties.value_of_reference(score,np.array([1,2])),
                                   [.9375,.9375,1.,.0625,1.])
        np.testing.assert_allclose(ties.value_of_reference(score,np.array([1,1])),
                                   [.9375,1.,1.,0.,0.])
        same = np.ones((2,2))
        np.testing.assert_allclose(ties.value_of_reference(same,np.array([1,2])),
                                   [1.,1.,1.,0.,0.])

    def test_exclusion_and_held_keys(self):
        n = 4
        y = np.ones((n,48,8,9))
        y[...,8] = np.arange(8)
        y[:,:32,0,0] = .6
        y[:,32:,1,0] = .7
        p = np.tile([.65,.35,0,0,0,0,0,0],(n,1))
        sup = np.tile([1,1,1,0,0,0,0,0],(n,1))
        r = native.audit(p,y,sup,np.ones(n,int),np.arange(n))
        d = r["multi"]["estimates"]
        self.assertEqual(r["single"]["n"],0)
        self.assertEqual(r["top_unreliable_with_alternative"]["n"],4)
        self.assertEqual(d["W90_top"][0],100.)
        self.assertAlmostEqual(d["S_top_minus_pi"][0],10.5)
        self.assertAlmostEqual(d["S_second_minus_rest_uniform"][0],-30*6/7)
        self.assertAlmostEqual(r["compare_remaining_bank"]["estimates"]["S_second_bank_minus_rest_bank"][0],-15.)
        self.assertNotIn("S_second_bank",d)

    def test_exact_dp(self):
        rng = np.random.default_rng(123)
        for _ in range(30):
            n = rng.integers(1,5,size=4)
            nodes = [(rng.random(k),rng.random(k)) for k in n]
            edges = [None]+[rng.integers(0,2,(p,q)) for p,q in zip(n,n[1:])]
            seq = [rng.integers(0,2,size=k) for k in n]
            a,b = ties.audit_run(nodes,edges,dict(execution=seq,main=seq),rng,2)
            ties.report(a,b)
            same = [z==z[u.argmax()] for z,(u,c) in zip(seq,nodes)]
            for key,sets in [("free",[range(k) for k in n]),("execution_locked",[np.flatnonzero(g) for g in same])]:
                best = max(ties.stats(nodes,edges,s)[0] for s in itertools.product(*sets))
                self.assertAlmostEqual(b[key][0],best)

    def test_packed_edges_split_and_semantic_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"design").mkdir()
            (d/"edges").mkdir()
            np.save(d/"design/split.npy",[0,0,1,1])
            np.save(d/"offset.npy",np.arange(0,13,3))
            np.save(d/"v1.npy",np.array([1.,0.,1.]*4)[:,None])
            np.save(d/"intent.npy",np.zeros(12,int))
            np.save(d/"design/label.npy",[0,1,2]*4)
            np.savez(d/"inputs.npz",M=np.ones((12,8)))
            (d/"manifest.json").write_text(json.dumps(dict(segments=[dict(ids=[0,1]),dict(ids=[2,3])])))
            bits = np.tile(np.packbits([0]*8+[1]),2)
            np.savez(d/"edges/00000.npz",bits=bits,idx=np.arange(4))
            out = ties.run(SimpleNamespace(p1=d,oracle=d,nav8=d,manifest=d/"manifest.json",
                                           v1=d/"v1.npy",repeats=2))
            for panel in out.values():
                self.assertAlmostEqual(panel["gaps"]["execution"]["unlock"],6.25)
                self.assertAlmostEqual(panel["gaps"]["main"]["unlock"],0.)
                self.assertAlmostEqual(panel["gaps"]["main"]["within"],6.25)
                self.assertEqual(panel["counts"]["edges"],1)
                self.assertEqual(panel["levels"]["free"]["raw_EC_pct"],100.)


if __name__=="__main__":
    unittest.main()
