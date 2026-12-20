from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import unittest
import numpy as np

import rebuild as r


class TestRebuild(unittest.TestCase):
    def test_regenerate_verify_and_report(self):
        n = 7
        rng = np.random.default_rng(59)
        ids = np.arange(n)[::-1]
        p = rng.normal(size=(n,2,16,8,3))
        v = rng.random((n,2,3,16))
        y = np.ones((n,2,16,9))
        y[...,8] = r.Z
        y[:,:,0,[0,1,7]] = 0
        runs,old = {},{}
        logs = ids%3
        ci = r.cache.ci_fn(logs)
        i,k = np.indices((n,2))
        for j,arm in enumerate(r.op.ARMS):
            z = v[:,:,j].argmax(2)
            runs[arm] = dict(chosen=z,z=r.Z[z],plans=p[i,k,z],y=y[i,k,z])
            old[arm+"-16"] = ci(r.cache.metrics(y[i,k,z],r.Z[z]))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"private"
            folder.mkdir()
            for j in range(3):
                np.savez(folder/f"part-{j}.npz",world=3,rank=j,keys=r.live.KEYS,sha=r.live.ARCHIVE,
                         row=ids[j::3],p=p[j::3],v=v[j::3])
            (root/"design").mkdir()
            np.save(root/"design/group.npy",np.arange(n)%3)
            np.save(root/"design/split.npy",np.ones(n))
            a = SimpleNamespace(folder=folder,p1=root,workers=1)
            with patch.object(r,"previous",return_value=(ids,runs,old,ci)):
                stub = SimpleNamespace(execute=lambda item:y[n-1-item[0],:,0])
                with patch.dict("sys.modules",label=stub):
                    self.assertEqual(r.per_scene((0,p[0])).shape,(2,16,9))
                np.savez(folder/"labels.npz",y=y,row=ids,pool=r.hashlib.sha256(p.tobytes()).hexdigest())
                r.report(a)
                out = json.loads((root/"reconstructed.json").read_text())
                self.assertAlmostEqual(out["oracle"]["best_S"][0],100)
                bad = y.copy()
                bad[0,0,:,8] = 100
                with self.assertRaises(AssertionError):
                    r.match(p,v,runs,bad)
                with self.assertRaises(AssertionError):
                    r.match(p+1,v,runs)


if __name__=="__main__":
    unittest.main()
