"""CPU tests for learning, same-pool diagnostics and input isolation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import json

import scene as sc
import audit
from test_direct import fixture
from live import FROZEN


class Tests(unittest.TestCase):
    def test_grad(self):
        gen = np.random.default_rng(123)
        x = gen.normal(size=(4,1760))
        a = gen.normal(size=(4,8,9))
        mem = gen.normal(size=(4,28,48))
        target = gen.uniform(size=(4,8,12))
        weight = np.asarray([1.,1.,1.5,.5])
        m = [w.astype(float) for w in sc.init(19,9)]
        for obj in ("mse","direct","part"):
            def run():
                return sc.compute(m,x,a,mem,target,weight,obj)
            loss,grads = run()
            for w,g in zip(m,grads):
                ix = np.argmax(abs(g))
                v = w.flat[ix]
                w.flat[ix] = v+1e-5
                high = run()[0]
                w.flat[ix] = v-1e-5
                low = run()[0]
                w.flat[ix] = v
                self.assertAlmostEqual(g.flat[ix],(high-low)/2e-5,places=7)

    def test_components(self):
        _,_,y = fixture(6,3)
        y[0,0,0] = [.5,.5,1,1,1,1,1,0,0]
        y[1,0,0] = [.0,1,0,1,1,1,1,0,0]
        d = sc.deficits(y)
        np.testing.assert_allclose(d.sum(-1).mean(1),1-y[...,0].mean(1),atol=1e-6)
        np.testing.assert_allclose(d[0,0,0],[.5,0,0,0])
        np.testing.assert_allclose(d[1,0,0],[1,0,0,0])
        y[0,0,0,0] = .3
        with self.assertRaises(AssertionError):
            sc.deficits(y)

    def test_gradient_learns_signal(self):
        n = 96
        rng = np.random.default_rng(213)
        mem = np.zeros((n,28,48),"f")
        mem[:,0,0] = rng.choice([-5,5],n)
        x = np.zeros((n,1760),"f")
        a = np.broadcast_to(np.eye(2,dtype="f"),(n,2,2))
        target = np.zeros((n,2,12),"f")
        target[np.arange(n),(mem[:,0,0]>0).astype(int),0] = 1.
        target[...,8] = 1-target[...,0]
        doc = sc.fit(x,a,target,mem,np.arange(64),np.arange(64,n),np.arange(n)//8,
                     "token_mse","one",19,200)
        ck = [doc[f"m{i}"] for i in range(10)]
        pred = sc.compute(ck,x[64:],a[64:],mem[64:])
        self.assertGreater((pred.argmax(1)==target[64:,:,0].argmax(1)).mean(),.90)

    def test_training_audit_and_isolation(self):
        n = 20
        x,p,y = fixture(n,3)
        tr,va = np.arange(14),np.arange(14,n)
        logs = np.arange(n)//2
        data = x,p,y,tr,va,logs,FROZEN
        rng = np.random.default_rng(43)
        b = rng.normal(size=(n,28,1536)).astype("f")*.1
        b += x[:,None,:1536]-b.mean(1,keepdims=True)
        with tempfile.TemporaryDirectory() as t, patch.object(sc.base,"arrays",return_value=data):
            path = Path(t)
            (path/"full").mkdir()
            np.savez(path/"full/labels.npz",row=np.arange(n)[::-1])
            np.savez(path/"train.npz",row=va.tolist()+tr.tolist(),blocks=np.concatenate([b[va],b[tr]]))
            sc.train(path,path,path/"models",sc.ARMS,2)
            with np.load(path/"models/one-token_mse-19.npz",allow_pickle=False) as m:
                np.testing.assert_allclose(m["off"],(b[tr]-b[tr].mean(1,keepdims=True)).mean(0),atol=2e-6)
                curve = m["curve"]
                self.assertEqual(m["epoch"],1+max(range(2),key=lambda i:(curve[i,0],-curve[i,1])))
            v,r,s = fixture(8,48)
            mem = b[:8]
            idx = np.arange(8)//2
            pi = v[:,-8:]
            z = pi.argmax(1)
            table = v,r[:,:32],pi,dict(D0=z),s,idx,mem
            doc = audit.run(table,None,path/"models",sc.ARMS,check=False)
            self.assertEqual(len(audit.curves(path/"models",sc.ARMS)),42)
            json.dumps(doc,allow_nan=False)
            self.assertIn("interaction_part",doc["pool16"]["differences"])
            self.assertIn("token_mse_minus_global_mse",doc["pool16"]["switch"])
            f = sc.Predictor(path/"models","state_mse","one")
            alt = v.copy()
            alt[:,:1536] *= -2
            alt[:,1560:] *= 2
            np.testing.assert_array_equal(f.scores(v,mem),f.scores(alt,None))
            with self.assertRaises(ValueError):
                f.scores(v,mem,r)
            p16 = r[:,:2].swapaxes(1,2).reshape(8,16,8,3)
            labels = np.tile(np.repeat(np.arange(8),2),(8,1))
            global_head = sc.Predictor(path/"models","global_mse","pool")
            np.testing.assert_array_equal(global_head.scores(v,None,p16,labels),
                                          global_head.scores(v,mem,p16,labels))
            h = sc.Predictor(path/"models","token_part","pool")
            preds = h.scores(v,mem,p16,labels)
            perm = rng.permutation(16)
            np.testing.assert_allclose(preds[:,perm],h.scores(v,mem,p16[:,perm],labels[:,perm]),atol=1e-6)
            np.testing.assert_allclose(preds[:1],h.scores(v[:1],mem[:1],p16[:1],labels[:1]),atol=2e-6)

    def test_regret_and_capture(self):
        z = np.repeat(np.arange(8),2)[None]
        y = np.ones((1,16,9))
        y[:,:,8] = z
        y[0,0,[0,1,7]] = 0
        y[0,1,[0,3]] = [7/12,0]
        scores = np.arange(16,0,-1)[None].astype(float)
        one = audit.pool({"a":scores},y,z)["a"]
        self.assertAlmostEqual(one["regret"][0],1)
        self.assertAlmostEqual(one["within_loss"][0],7/12)
        self.assertAlmostEqual(one["top4_ceiling"][0],1)
        self.assertTrue(one["missW90"][0])
        self.assertTrue(one["avoidable_zero"][0])
        change = audit.change(-scores,scores,y[...,0],z)
        self.assertAlmostEqual(change["class_change"][0]+change["within_change"][0],1)


if __name__ == "__main__":
    unittest.main()
