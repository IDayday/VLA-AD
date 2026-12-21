import unittest
import numpy as np
from metrics26 import metrics,summary


class TestMetrics(unittest.TestCase):
    def setUp(self):
        y = np.ones((4,16,9))
        y[...,8] = np.arange(8).repeat(2)
        y[:,0,0] = .15
        y[:,0,2] = y[:,0,7] = 0
        y[:,1,4] = y[:,1,7] = 0
        self.y = y
        self.q = y[...,0].copy()
        self.p = 1-self.q

    def test_changes_and_confidence(self):
        y = self.y
        self.p[0] = self.q[0]
        x = metrics(self.q,y[...,1:7],y,self.p)
        z = metrics(self.p,y[...,1:7],y,self.q)
        np.testing.assert_allclose(x["rescue_delta"],[0,.85,.85,.85])
        np.testing.assert_allclose(x["delta"],x["rescue_delta"]+x["mid_delta"]+x["rest_delta"])
        np.testing.assert_allclose(z["new_collapse"],[0,1,1,1])
        np.testing.assert_allclose(z["high_Q_severe_loss"],[0,.85,.85,.85])
        np.testing.assert_allclose(x["random_S"],self.q.mean(1))

    def test_conditioned_pairs_and_aggregation(self):
        y = self.y
        y[1:,0,2] = 1
        y[0,0,1] = 0
        y[2,2,3] = .2
        x = metrics(self.q,y[...,1:7],y,self.p)
        z = metrics(self.p,np.zeros_like(y[...,1:7]),y,self.p)
        logs = [0,1,1,1]
        a = summary(x,logs)
        self.assertIsNone(a["pair_DAC_nc"])
        self.assertEqual(a["pair_DAC_support"][0],50)
        self.assertEqual(a["pair_DAC"],[100,None,None])
        self.assertAlmostEqual(a["pair_EP_support"][0],100/6)
        self.assertAlmostEqual(a["pair_TTC_gate"][0],100)
        b = summary(x,logs,reference=z)
        self.assertEqual(b["pair_TTC_gate"],[50,50,50])
        self.assertEqual(b["pair_cross"],[100,100,100])
        self.assertEqual(b["pair_same"],[100,100,100])
        self.assertEqual(b["pair_DAC_support"][0],50)
        z["pair_DAC_support"] *= 0
        with self.assertRaises(ValueError):
            summary(x,logs,z)

    def test_bad_data(self):
        self.q[1,4] = np.nan
        with self.assertRaises(ValueError):
            metrics(self.q,self.y[...,1:7],self.y,self.p)


if __name__=="__main__":
    unittest.main()
