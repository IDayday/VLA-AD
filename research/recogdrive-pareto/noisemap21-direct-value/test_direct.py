import unittest
from pathlib import Path
import tempfile
import json
import numpy as np
import optimize as op
import live
import assess
import allocation
import exploration_check as toy


def fixture(n,k):
    g = np.random.default_rng(121)
    x = g.normal(size=(n,1760)).astype("f")
    x[:,-8:] = g.dirichlet(np.ones(8),n)
    p = g.normal(size=(n,k,8,8,3)).astype("f")
    y = np.ones((n,k,8,9))
    y[...,2] = (p[...,2,1]>-.4)
    y[...,3] = np.clip(p[...,5,0],0,1)
    y[...,0] = y[...,2]*(7+5*y[...,3])/12
    y[...,7] = y[...,2]
    y[...,8] = np.arange(8)
    return x,p,y


class TestDirect(unittest.TestCase):
    def test_gradient(self):
        gen = np.random.default_rng(123)
        x = gen.normal(size=(3,1760))
        a = gen.normal(size=(3,8,9))
        y = gen.uniform(size=(3,8,8))
        m = [w.astype(float) for w in op.base.init(19,9)]
        for arm in op.ARMS:
            def calc():
                return op.decision_step(x,a,m,y,np.array([.75,.75,1.5]),arm)
            _,gs = calc()
            for w,g in zip(m,gs):
                i = np.argmax(abs(g))
                h = 1.e-5
                old = w.flat[i]
                w.flat[i] = old+h
                plus = calc()[0]
                w.flat[i] = old-h
                minus = calc()[0]
                w.flat[i] = old
                self.assertAlmostEqual(g.flat[i],(plus-minus)/(2*h),places=6)

    def test_signal(self):
        t = np.array([[0.,.4,.9],[.8,.8,.8]])
        s = np.ones_like(t)*.5
        loss,g = op.loss_of_choice(s,t,'direct')
        self.assertGreater(g[0,0],0)
        self.assertLess(g[0,2],0)
        np.testing.assert_allclose(g[1],0,atol=1e-14)
        self.assertGreater(loss[0],op.loss_of_choice(s-.02*g,t,'direct')[0][0])
        self.assertAlmostEqual(loss[1],0)
        np.testing.assert_allclose(g.sum(1),0,atol=1e-12)
        w = op.equal_weights(np.array([1,1,2]))
        self.assertAlmostEqual(w[0]+w[1],w[2])

    def test_replay(self):
        x,p,y = fixture(12,3)
        tr,va = np.arange(8),np.arange(8,12)
        logs = np.arange(12)//2
        stamp = json.loads((op.base.DATA/"fitting.json").read_bytes())["full"]["generator"]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"top1"
            out.mkdir()
            for kind in op.KINDS:
                prem = op.prepare(x,p,y,kind,tr)
                if kind=="one":
                    other = op.prepare(x,2*p,y,kind,tr)
                    np.testing.assert_array_equal(prem[1],other[1])
                    np.testing.assert_allclose(prem[2][...,0],y[...,0].mean(1),rtol=2e-7)
                for seed in op.SEEDS:
                    docs = op.fit(prem,tr,va,logs,"direct",seed,2,kind)
                    self.assertEqual(set(docs),{"top1","error"})
                    for rule,doc in docs.items():
                        curve = np.array(doc["curve"])
                        self.assertEqual(curve[doc["epoch"]-1,0 if rule=="top1" else 1],
                                         curve[:,0].max() if rule=="top1" else curve[:,1].min())
                    np.savez(out/f"{kind}-direct-{seed}.npz",**docs["top1"],sha=stamp)
            h = op.Planner(out,"direct")
            for k in (1,8,16):
                live.fingerprint(out,"direct",k)
                r = live.select_plan(x[:1],h,k,lambda i,z:p[0,i%3,z])
                np.testing.assert_array_equal(r[0],p[0,r[3]%3,r[1]])
            v,b,q = fixture(6,48)
            z = v[:,-8:].argmax(1)
            test = assess.shots(v,b[:,:32],v[:,-8:],dict(D0=z,V3=z,FullR=z),
                                q,np.arange(6)//2,dict(direct=h),verify=False)
            self.assertEqual(set(test),{"one","pool8","pool16"})
            for k in ("pool8","pool16"):
                a = test[k]["levels"]
                self.assertGreaterEqual(a["oracle_S"]["S"][0],a["direct"]["S"][0])
                self.assertAlmostEqual(a["direct"]["regret"][0],
                                       a["direct"]["class_loss"][0]+a["direct"]["within_loss"][0])

    def test_bounds(self):
        np.testing.assert_allclose(allocation.allocate([1,4],[0,0],4),[1/3,2/3])
        np.testing.assert_allclose(allocation.allocate([0,0],[0,0],4),[.5,.5])
        q = allocation.allocate([100,1],[0,.8],4)
        self.assertAlmostEqual(1-(1-q[1])**4,.8)
        with self.assertRaises(ValueError):
            allocation.allocate([1]*7,[.5]*7,4)
        a = toy.coefficients()
        q = allocation.allocate(list(a.values()),[0,0],4)
        v = toy.evaluate(dict(zip(a,q)),a)
        self.assertLess(v["discover_best_probability"],.04)
        self.assertLess(v["second_moment_above_minimum"],1e-10)
        self.assertEqual(allocation.panel('D0')['positive_cov_pairs'],21)


if __name__=="__main__":
    unittest.main()
