"""Deterministic fixtures, independent of the private archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import ranker as r
import replay as e
import fair_value


def fixture(n,k):
    g = np.random.default_rng(45)
    x = g.normal(size=(n,1760)).astype("f")
    x[:,-8:] = g.dirichlet(np.ones(8),n)
    p = g.normal(size=(n,k,8,8,3)).astype("f")
    y = np.ones((n,k,8,9))
    y[...,2] = (p[...,2,1] > -.3)
    y[...,3] = np.clip(p[...,5,0],0,1)
    y[...,0] = y[...,2] * (7+5*y[...,3])/12
    y[...,7] = y[...,2]
    y[...,8] = np.arange(8)
    return x,p,y


class Tests(unittest.TestCase):
    def test_archive(self):
        self.assertEqual(r.at([3,2,9],[2,3]).tolist(),[1,0])
        for ids,query in [([3,2,9],[8]),([3,3],[3]),([3,9],[9,9])]:
            with self.assertRaises(ValueError):
                r.at(ids,query)
        _,_,y = fixture(4,3)
        r.validate(y)
        y[0,1,2,7] = 1-y[0,1,2,7]
        with self.assertRaises(AssertionError):
            r.validate(y)

    def test_grad(self):
        x,p,y = fixture(4,3)
        x = x.astype(float)
        a = r.inputs(x,p,"rank").astype(float)
        model = [w.astype(float) for w in r.init(19,a.shape[-1])]
        target = r.truth(y)
        def calc():
            return r.forward(x,a,model,target,True)
        _,grads = calc()
        for w,g in zip(model,grads):
            i = np.argmax(abs(g))
            h = 1.e-5
            orig = w.flat[i]
            w.flat[i] = orig+h
            plus = calc()[0]
            w.flat[i] = orig-h
            minus = calc()[0]
            w.flat[i] = orig
            self.assertAlmostEqual(g.flat[i], (plus-minus)/(2*h), places=6)

    def test_selection(self):
        n = 10
        x,p,y = fixture(n,3)
        logs = np.arange(n)//2
        train, val = np.arange(8), np.arange(8,10)
        with self.assertRaises(ValueError):
            r.fit(x,p,y,train,np.arange(7,10),logs,"intent",19,1)
        x2,plans,q = fixture(n,48)
        pi = x2[:,-8:].astype(float)
        pi /= pi.sum(1,keepdims=True)
        preds = {}
        for mode in r.MODES:
            doc = r.fit(x,p,y,train,val,logs,mode,19,2)
            preds[mode] = r.predict(doc,x2,plans[:,:32])
            alt = plans[:,:32].copy()
            alt[:,5,4] += .5
            new = r.predict(doc,x2,alt)
            changed = (np.abs(new-preds[mode])>1.e-6).any(-1)
            self.assertEqual(changed.sum(),0 if mode=="intent" else n)
            for policy in ("top3", "equal"):
                keys,req = e.slots(pi,pi.argmax(1),16,policy,1)
                which = np.arange(n)[:,None],keys,req
                actual = plans[which]
                idx,out,v = r.choose([doc],x2,actual,req)
                np.testing.assert_allclose(v,preds[mode][which],atol=1.e-6)
                np.testing.assert_array_equal(out,actual[np.arange(n),idx])
            if mode=="intent":
                np.testing.assert_array_equal(new[:,0],new[:,21])
        routes = {k:pi.argmax(1) for k in ("V3","FullR","D0")}
        report = e.panel(preds,pi,routes,q,logs,False)
        result = report["pools"]["equal_16"]["levels"]
        self.assertGreaterEqual(result["oracle_S"]["S"][0],result["rank"]["S"][0])
        self.assertGreaterEqual(result["oracle_R"]["R"][0],result["rank"]["R"][0])
        self.assertLessEqual(result["rank"]["conditional_capture_pct"],100.)
        self.assertEqual(len(report["pools"]),15)

    def test_static(self):
        prior = np.array([[.9,.1,0,0,0,0,0,0],[.125]*8])
        key,z = e.slots(prior,prior.argmax(1),16,"top3",0)
        self.assertEqual((z[0]==0).sum(),14)
        self.assertEqual((z[1]==0).sum(),6)
        self.assertEqual(len(set(key[1])),16)
        _,za = e.slots(prior,np.array([7,1]),16,"anchor",0)
        np.testing.assert_array_equal(za[:,0],[7,1])
        np.testing.assert_array_equal(np.sort(za[1]),np.sort(z[1]))
        self.assertEqual((za[0]==7).sum(),1)
        for k in (8,16,32):
            key,z = e.slots(prior,prior.argmax(1),k,"equal",3)
            self.assertEqual(len(set(key[0])),k)
            np.testing.assert_array_equal(np.bincount(z[0]),np.full(8,k//8))

    def test_ablation_generator(self):
        with TemporaryDirectory() as t:
            dst = Path(t)/"new"
            fair_value.create(dst)
            src = (dst/"learn_fair.py").read_text()
            self.assertIn("mask.fill_(1)",src)
            self.assertIn("pred[..., 8] <= pred[..., 5]",src)
            with self.assertRaises(FileExistsError):
                fair_value.create(dst)


if __name__=="__main__":
    unittest.main()
