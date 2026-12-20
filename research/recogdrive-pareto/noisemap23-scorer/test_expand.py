"""No torch, GPU, accelerator archive, or simulator required."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import expand as ex


class ExpandTests(unittest.TestCase):
    def test_log_isolation_and_shards(self):
        split = np.zeros(105000,dtype=int)
        split[88000:] = 1
        g = np.arange(len(split))//1000
        ids = np.random.default_rng(91).choice(88000,8192,replace=False)
        rows,held = ex.partition(g,split,ids)
        self.assertEqual(len(set(ids)&set(rows)),0)
        self.assertEqual(len(set(g[ids[held]])&set(g[rows])),0)
        self.assertTrue((split[rows]==0).all())
        parts = list(ex.chunks(rows,26222))
        self.assertEqual(len(parts),104)
        np.testing.assert_array_equal(np.concatenate([a for _,_,a in parts]),rows[:26222])
        full = list(ex.chunks(rows,-1))
        self.assertTrue(all(i==j and np.array_equal(a,b) for (_,i,a),(_,j,b) in zip(parts,full)))
        self.assertEqual(len(np.concatenate([a for _,_,a in full])),len(rows))
        g[-1] = 0
        with self.assertRaises(ValueError):
            ex.partition(g,split,ids)

    def test_full_layout_hash_and_prefix(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t/"design").mkdir()
            (t/"full").mkdir()
            g = np.arange(105000)//1000
            split = (g>=88).astype(int)
            old = np.arange(88)
            held = np.random.default_rng(416020).permutation(old)[:round(len(old)*.2)]
            # Ensure all 88 logs participate in the old split.
            a = np.arange(105000).reshape(105,1000).T.reshape(-1)
            ids = np.sort(np.r_[a[np.isin(g[a],held)][:1646],
                                a[(~np.isin(g[a],held))&(split[a]==0)][:6546]])
            origin = {}
            for k,v in (("group",g),("split",split)):
                path = t/"design"/(k+".npy")
                np.save(path,v)
                origin["design/design/"+path.name] = ex.sha(path)
            path = t/"full/labels.npz"
            np.savez(path,row=ids,sha=ex.PROOF["generator"])
            mask = np.isin(g[ids],held)
            proof = dict(labels=ex.sha(path),training_hash=hashlib.sha256(ids[~mask].tobytes()).hexdigest(),
                         validation_hash=hashlib.sha256(ids[mask].tobytes()).hexdigest())
            with patch.dict(ex.PROOF,proof), patch.dict(ex.ORIGIN,origin):
                rows,_ = ex.layout(t,t)
                for _,i,rr in ex.chunks(rows,256):
                    n = len(rr)
                    x = np.zeros((n,1760))
                    x[:,-8:] = 1/8
                    x[:,0] = rr
                    p = np.zeros((n,25,8,3))
                    p[:,:,0,0] = np.arange(25)
                    y = np.ones((n,25,9))
                    y[...,8] = np.arange(25)%8
                    raw = t/f"raw-{i}.npz"
                    ex.store(raw,row=rr,x=x,plans=p,sha=ex.PROOF["generator"],keys=ex.KEYS)
                    ex.store(t/f"score-{i}.npz",row=rr,y=y,digest=ex.sha(raw),independent=True)
                    with self.assertRaises(FileExistsError):
                        ex.store(raw,row=rr)
                rr,x,p,y,gg = ex.extra(t,t,t,215)
                np.testing.assert_array_equal(rr,rows[:215])
                np.testing.assert_array_equal(gg,g[rr])
                np.testing.assert_array_equal(x[:,0],rr)
                self.assertEqual(p.shape,(215,3,8,8,3))
                self.assertEqual(y.shape,(215,3,8,9))
                np.testing.assert_array_equal(p[0,:,:,0,0],np.arange(24).reshape(3,8))
                with (t/"raw-0.npz").open("ab") as f:
                    f.write(b"x")
                with self.assertRaisesRegex(ValueError,"hash"):
                    ex.extra(t,t,t,8)
                with path.open("ab") as f:
                    f.write(b"x")
                with self.assertRaisesRegex(ValueError,"label SHA"):
                    ex.extra(t,t,t,8)

    def test_independent(self):
        p = np.arange(25.)[:,None]
        ex.independent(7,p,p,lambda task: task[1])
        with self.assertRaises(AssertionError):
            ex.independent(7,p,p,lambda task: task[1]/len(task[1]))


if __name__=="__main__":
    unittest.main()
