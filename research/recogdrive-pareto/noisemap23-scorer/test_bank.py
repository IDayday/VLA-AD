"""Synthetic tests for scored plan bank. No real IDs, torch, simulator or remote access."""
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import bank


class TestBank(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        n = 24
        self.nav,self.high,self.p1 = root/"nav",root/"high",root/"p1"
        design = self.p1/"design"
        for path in (self.nav,self.high,design):
            path.mkdir(parents=True)
        g = np.arange(n)//2
        split = (g>=10).astype("i1")
        tokens = np.arange(n).astype("U4")
        offsets = np.r_[0,np.tile([1,2,8],8).cumsum()]
        total = int(offsets[-1])
        plans = np.broadcast_to(np.arange(total)[:,None,None],(total,8,3)).astype("f")
        y = np.ones((total,7),"f")
        y[::2,1]=0
        y[:,0]=y[:,1]
        for path,items in [(self.nav,dict(plan=plans,offset=offsets,tokens=tokens)),
                           (self.high,dict(tokens=tokens)),(root,dict(v1=y)),
                           (design,dict(group=g,split=split))]:
            for k,v in items.items():
                np.save(path/f"{k}.npy",v)
        (root/"merged.json").write_text(json.dumps(dict(n_candidate=total,test_overlap=0)))
        src = dict(log_groups=bank.digest(g),split=bank.digest(split),tokens=bank.digest(tokens),
                   score=bank.file_digest(root/"v1.npy"),plans=bank.file_digest(self.nav/"plan.npy"),
                   offset=bank.file_digest(self.nav/"offset.npy"))
        receipt = root/"receipt.json"
        fit = root/"fit.json"
        receipt.write_text(json.dumps(dict(rows=20,sources=src)))
        rows = np.sort(np.random.default_rng(416019).choice(np.arange(20),16,replace=False))
        logs = np.unique(g[rows])
        hold = np.random.default_rng(416020).permutation(logs)[:round(.2*len(logs))]
        mask = np.isin(g[rows],hold)
        fit.write_text(json.dumps(dict(full=dict(training_hash=bank.digest(rows[~mask]),
                                                  validation_hash=bank.digest(rows[mask])))))
        patches=patch.multiple(bank,N_SCENES=n,N_PLANS=total,BASE_N=16,RECEIPT=receipt,FIT=fit)
        patches.start()
        self.addCleanup(patches.stop)
        self.orig,self.expand,self.val=bank.training_rows(self.p1)
        self.b = self.make(self.expand)

    def make(self,ids):
        return bank.Bank(self.nav,self.p1,self.high,ids)

    def test_isolation(self):
        for ids in ([0.],[-1],[21],[self.val[0]],[self.val[0]^1],[self.orig[0]]*2):
            with self.assertRaises(ValueError):
                self.make(ids)
        for row in (-1,self.val[0],23):
            with self.assertRaises(ValueError):
                self.b.sample(row,1,0)
        row = self.expand[0]
        p,y=self.b.sample(row,3,1)
        p.fill(999)
        y.fill(999)
        p,y=pickle.loads(pickle.dumps(self.b)).sample(row,3,1)
        self.assertFalse((p==999).any())
        self.assertFalse((y==999).any())

    def test_alignment_and_repeats(self):
        for row in self.expand:
            p,y=self.b.sample(row,6,17)
            a,b=self.b.sample(row,6,17)
            self.assertEqual((p.shape,y.shape),((6,8,3),(6,7)))
            self.assertEqual((p.dtype,y.dtype),(np.float32,np.float32))
            np.testing.assert_array_equal(a,p)
            np.testing.assert_array_equal(b,y)
            np.testing.assert_array_equal(p[:,0,0]%2,y[:,0])
            size=(1,2,8)[row%3]
            self.assertEqual(len(np.unique(p[:,0,0])),min(6,size))
        audit=bank.audit(self.b,self.expand,6,3,17)
        self.assertEqual(audit["drawn"],len(self.expand)*18)
        self.assertGreater(audit["short_rows"],0)
        self.assertLessEqual(audit["distinct_fraction"],1)
        self.assertTrue(np.allclose(audit["fraction_fail_five"],audit["fraction_zero"]))

    def test_mismatched_inputs(self):
        bad = np.ones((3,7))
        bad[2,1]=0
        with self.assertRaises(AssertionError):
            bank.validate_score(bad)
        for name in ("v1.npy","nav/plan.npy","nav/offset.npy","high/tokens.npy"):
            path = self.p1.parent/name
            raw = path.read_bytes()
            np.save(path,np.arange(7))
            with self.assertRaises((ValueError,AssertionError)):
                self.make(self.expand)
            path.write_bytes(raw)


if __name__=="__main__":
    unittest.main()
