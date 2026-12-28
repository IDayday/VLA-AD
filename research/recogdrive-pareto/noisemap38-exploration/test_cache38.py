"""CPU-only miniature panel. Run from this directory."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]/"noisemap37-recovery"))
import cache38 as c


def panel(picks):
    n = len(picks)
    y = np.ones((10,9))
    y[picks,0] = .8
    y[picks,5] = 0.
    first = np.ones((n,9))
    second = y[picks]
    f=dict(row=6, picks=np.asarray(picks,int), parent=y, z=np.ones(10),
           kind=["comfort"]*n, scores=y[picks], slot=np.tile(picks,2),
           arm=np.repeat([0,1],n), result=np.vstack([first,second]), usable=np.zeros(n,bool))
    pilot = np.ones((8,9))
    pilot[:2] = y[[0,5]]
    return f,dict(pilot_scores=pilot,tail_seconds=1.,wall_latency_s=1.)


class Replays(unittest.TestCase):
    def test_empty(self):
        s={}
        c.fast(s,dict(row=6,picks=np.array([],int),parent=np.ones((10,9))),panel([])[1])
        self.assertEqual(s["pool/has90/H"]["best_increment"],0.)
        self.assertEqual(s["pool/has90/H"]["transitions"],20)

    def test_quota(self):
        s={}
        f,a=panel(list(range(10)))
        a["pilot_scores"][:]=f["parent"][:8]
        c.fast(s,f,a)
        self.assertEqual(s["pool/no90/H"]["transitions"],8)
        self.assertEqual(s["pool/no90/H"]["has90"],0)
        m=s["pool/no90/safetyH_comfortI"]
        self.assertEqual(m["strict"],4)
        self.assertAlmostEqual(m["mean16"],.85)
        self.assertAlmostEqual(m["best_increment"],.20)
        self.assertEqual(s["rank2/70to90/comfort/live0"]["left_only"][1],5)
        self.assertEqual(s["rank2/70to90/comfort/live0"]["joint_n"][3],0)
        self.assertEqual(s["rank1/70to90/comfort/live0"]["wsq"][1,0],5)

    def test_spare_not_self(self):
        s={}
        f,a=panel([3])
        c.fast(s,f,a)
        m=s["rank1/70to90/comfort/live0"]
        self.assertEqual(m["both"][0],1)
        self.assertEqual(s["pool/has90/I"]["activated"],0)
        self.assertEqual(s["pool/has90/I"]["good12"],12)

    def test_symptoms(self):
        f,_=panel([0])
        s={}
        sev=np.array([[1.1,1.2,0.,0.,0.,0.]])
        data=dict(severity=sev,peak=np.array([[0.,4.,0.,0.,0.,0.]]),sign=np.ones((1,6)),
                  child_severity=np.stack((sev*0.,sev),axis=1),
                  score=f["scores"],child_score=f["result"][None])
        c.comfort_sums(s,f,data)
        m=s["rank1/70to90/comfort/s1"]
        self.assertEqual(m["time_hist"][1,4],1)
        self.assertEqual(m["coexist"][1,0],1)
        self.assertEqual(m["strict_no_new"].sum(),1)
        self.assertEqual(m["bit_disagree"].sum(),0)


if __name__=="__main__":
    unittest.main()
