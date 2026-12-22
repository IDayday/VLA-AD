"""Small synthetic panels. No private files or model runtime required."""
import unittest
import numpy as np

import convert28 as c


class Conversion(unittest.TestCase):
    def setUp(self):
        self.y = np.ones((3,16,8,9),dtype="f")
        self.y[...,8] = np.arange(8)
        self.y[...,0] = [.5,1.,.3,.3,.3,.3,.3,.3]
        self.y[2,:,:,0] = [1.,0.,.3,.3,.3,.3,.3,.3]
        self.y[2,:,1,7] = 0
        self.p = np.tile([.6,.34]+[.01]*6,(3,1))

    def test_greedy_and_stochastic(self):
        p = self.p.copy()
        p[:,0] -= [.1,.3,.3]
        p[:,1] += [.1,.3,.3]
        m = c.measure(p,self.p,self.y)
        np.testing.assert_allclose(m["dJ"],[.05,.15,-.3])
        np.testing.assert_allclose(m["dJ_unchanged"],[.05,0.,0.])
        np.testing.assert_allclose(m["mass_to_better"],[.1,.3,0.])
        np.testing.assert_allclose(m["dJ"],m["dJ_unchanged"]+m["dJ_switched"])
        np.testing.assert_allclose(m["dG"],[0,.5,-1.])
        np.testing.assert_allclose(m["dG"],m["gained"]-m["given_back"])
        np.testing.assert_allclose(m["tv"],[.1,.3,.3])
        np.testing.assert_array_equal(m["lost90"],[0.,0.,1.])
        np.testing.assert_array_equal(m["gain90"],[0.,1.,0.])
        np.testing.assert_array_equal(m["W"],[1.,1.,0.])

    def test_curve_and_paired_interval(self):
        w = np.zeros((9,1,8))
        w[-1,0,1] = 2
        x = np.ones((3,1))
        start = c.trajectory(w*0,x,self.p,self.y)
        trial = c.trajectory(w,x,self.p,self.y)
        ci = c.ci_fn(np.array([0,0,1]))
        d = c.paired(ci,trial,start)
        np.testing.assert_allclose(d["32768"]["G"],[-25.,-100.,50.])
        np.testing.assert_allclose(d["area"]["G"],np.array([-25.,-100.,50.])/16)
        np.testing.assert_allclose(d["0"]["G_minus_J"],0)

    def test_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            c.measure(-self.p,self.p,self.y)


if __name__=="__main__":
    unittest.main()
