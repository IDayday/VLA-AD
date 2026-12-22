import unittest
import numpy as np
import rerank28 as r


class AuditTest(unittest.TestCase):
    def test_masks(self):
        q = np.zeros((2,16))
        q[:,15] = 1.
        q[:,5] = .8
        v = np.zeros((2,8))
        np.testing.assert_array_equal(r.choose(q,v,2),[0,0])
        np.testing.assert_array_equal(r.choose(q,v,3),[5,5])
        v[:,7] = 1.
        np.testing.assert_array_equal(r.choose(q,v,4),[15,15])
        with self.assertRaises(ValueError):
            r.choose(q,v,8)

    def test_cached_effects(self):
        q = np.zeros((4,16))
        q[:,15] = 1.
        v = np.zeros((4,8))
        w = v.copy()
        w[:,7] = 1.
        y = np.ones((4,16,9))
        y[:,:,8] = r.routing.Z
        y[[0,2],15,0] = 0.
        y[[0,2],15,7] = 0.
        y[[1,3],0,0] = .5
        y[[1,3],0,7] = 0.
        ci = r.p.cache.ci_fn(np.array([0,1]))
        report = r.audit(q,dict(Dense4096=w,repeat=v),y,ci)
        self.assertEqual(report["full"]["S"][0],50)
        self.assertEqual(report["levels"]["repeat_2"]["S"][0],75)
        d = report["paired"]["repeat_2_minus_Dense4096_2"]
        for k,x in dict(S=25,gained=50,given_back=25,new_severe=50,fixed_severe=50,WS=0).items():
            self.assertEqual(d[k][0],x)

    def test_reference(self):
        rng = np.random.default_rng(233)
        q = rng.normal(size=(8,16))
        v = rng.normal(size=(4,8)).repeat(2,axis=0)
        y = np.ones((8,16,9))
        y[...,8] = r.routing.Z
        y[...,0] = rng.random((8,16))
        y[...,7] = rng.integers(0,2,(8,16))
        ci = r.p.cache.ci_fn(np.array([0,0,0,1]))
        d = r.audit(q,dict(Dense4096=v),y,ci)
        old = r.routing.summarize(q,v,y)
        for m in r.M:
            fields = ("delta","S","WS","prune_loss","rerank_loss","oracle","lost_W90")
            ref = ci({k:old[f"v{m}_{k}"].reshape(-1,2) for k in fields})
            for k in fields:
                np.testing.assert_allclose(d["levels"][f"Dense4096_{m}"][k],ref[k])


if __name__=="__main__":
    unittest.main()
