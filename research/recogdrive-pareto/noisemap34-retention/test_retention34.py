"""Research-side tests with synthetic inputs. Never run on experiment files."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import numpy as np
from retention34 import Dual, actor_coeff, motion, anchors, targets, START, PERIOD, LIMIT
from queue34 import jobs,slots
from engine34 import tape
from export34 import stage
import json
import gzip

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"noisemap33-replay"))


def success(n):
    y=np.zeros((n,16,11))
    y[...,0]=.95
    y[...,7]=1
    y[...,8]=np.repeat(np.arange(8),2)
    y[:,2:8,9:]=1
    return y


class Retention(unittest.TestCase):
    def test_speed_against_original(self):
        from semantic import _speed
        x=np.zeros((16,41,11))
        x[:,:,3]=6.
        x[4:6,:,3]+=np.linspace(0,3,41)
        x[6:8,:,3]-=np.linspace(0,2,41)
        x[3,:,3]+=np.linspace(0,1.4,41)
        x[5,:,3]+=np.linspace(0,-1.6,41)
        y=motion(x)
        for j in range(2,8):
            r=_speed({},x[j,:,3],.1,j//2,True)
            np.testing.assert_array_equal(y[j],[bool(r),r is not None])
        self.assertEqual(y[3,1],0)
        with self.assertRaises(ValueError):motion(x[:,:40])

    def test_independent_reference(self):
        s=np.ones((4,8),bool)
        s[0,1:]=False
        a,b=success(4),success(4)
        a[1,2,9]=0
        b[2,2,7]=0
        b[2,3,0]=.89
        a[3,6:8,0]=.82
        m,r=anchors(s,a,b)
        np.testing.assert_array_equal(m,[[0,0,0],[0,1,1],[1,1,1],[1,1,0]])
        np.testing.assert_array_equal(r[2,0],[.5,0.])
        self.assertNotEqual(tape([1],1)[0],tape([1],2)[0])

    def test_direction_and_sparse_groups(self):
        y=success(2)
        y[0,3,7]=0
        y[0,6,0]=.5
        m=np.array([[1,0,1],[0,0,0]],bool)
        c,t=actor_coeff(y,m,np.full((2,3,2),.5),np.array([2,0,2]),np.ones((3,2)))
        self.assertGreater(c[0,2],0)
        self.assertLess(c[0,3],0)
        self.assertEqual(c[0,6],0)
        self.assertFalse(c[1].any())
        np.testing.assert_array_equal(t[0],[1,2,.5,.5,.5,.5])
        np.testing.assert_array_equal(t[2],[1,2,.5,.5,1,.5])
        c,_=actor_coeff(y,m*False,np.zeros((2,3,2)),np.zeros(3),np.ones((3,2)))
        self.assertFalse(c.any())

    def test_exact_bernoulli_gradient(self):
        # One active group with two independent samples and a nonzero baseline.
        for p in (.03,.4,.88):
            expectation=0.
            for i in (0,1):
                for j in (0,1):
                    y=success(1)
                    y[0,2:4,7]=[i,j]
                    c,_=actor_coeff(y,np.array([[1,0,0]]),np.full((1,3,2),.73),
                                    np.array([1,0,0]),np.ones((3,2)))
                    expectation+=p**(i+j)*(1-p)**(2-i-j)*np.dot(c[0,2:4],[i-p,j-p])
            self.assertAlmostEqual(expectation,p*(1-p))

    def test_deferred_sync_resume(self):
        data=np.array([[1,2,1,1,0,0],[1,2,0,0,1,1],[0,0,0,0,0,0]],float)
        a=Dual("G2")
        for i in range(PERIOD-1): a.advance(data)
        self.assertTrue((a.weights==START).all())
        b=Dual("G2")
        b.restore(json.loads(json.dumps(a.state())))
        a.advance(data)
        b.advance(data*.25+data*.75)
        self.assertEqual(a.state(),b.state())
        self.assertTrue((a.weights[0]>START).all())
        self.assertTrue((a.weights[1]==0).all())
        self.assertTrue((a.weights[2]==START).all())
        f=Dual("G1")
        for i in range(5*PERIOD):
            f.advance(data)
            a.advance(data)
        self.assertTrue((f.weights==START).all())
        self.assertTrue((a.weights[0]==LIMIT).all())

    def test_queue_dependencies(self):
        with TemporaryDirectory() as tmp,patch.dict(os.environ,dict(OUT34=tmp,RUNTIME32=tmp,CF34_PAIRS="")):
            a=SimpleNamespace(seed=901931,workers=2,shards=8,devices="3,4",train_slots="0,1;2")
            slots(a)
            a.devices="2"
            with self.assertRaises(ValueError): slots(a)
            seq=jobs(a)
            self.assertEqual(len({j.name for j in seq}),len(seq))
            self.assertEqual(len([j for j in seq if j.kind=="eval"]),42)
            self.assertEqual(len([j for j in seq if j.kind=="train"]),2)
            self.assertFalse(any(j.kind=="cf" for j in seq))
            self.assertTrue(all(j.needs[0].name=="frozen.npz" for j in seq if j.kind=="train"))
            self.assertFalse(any("G0" in j.name for j in seq))
            a.seed+=1
            self.assertEqual(len([j for j in jobs(a) if j.kind=="train"]),3)

    def test_export(self):
        with TemporaryDirectory() as tmp,patch.dict(os.environ,dict(OUT34=tmp)):
            dest=Path(tmp)/"stage"
            folder=Path(tmp)/"private/seed901931/training/G1"
            r=folder/"records/epoch01"
            r.mkdir(parents=True)
            (folder/"config.json").write_text('{"per_epoch":2}')
            (folder/"progress.json").write_text('{"step":1}')
            (r/"step000001.json").write_text('{"step":1}\n')
            (folder/"private.pt").write_bytes(b"private")
            stage(dest,901931)
            self.assertFalse(list(dest.rglob("*.pt")))
            with gzip.open(next(dest.rglob("*.jsonl.gz"))) as f:
                self.assertEqual(json.loads(f.readline())["step"],1)


if __name__=="__main__":
    unittest.main()

