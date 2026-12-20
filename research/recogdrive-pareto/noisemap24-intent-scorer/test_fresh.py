"""Synthetic checks of the independent-noise collection path. No simulator required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import fresh as f


class FreshTests(unittest.TestCase):
    def test_disjoint_and_reusable(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            d = base/"noisemap23-scorer-results"
            (d/"Dense4096").mkdir(parents=True)
            fit = np.arange(92)
            pool = np.arange(92,92+61152)
            held = np.arange(pool[-1]+1,pool[-1]+20)
            groups = np.zeros(held[-1]+1,int)
            groups[held] = 1
            prefix = pool[:26222]
            info = dict(extra=len(prefix),eligible=len(pool),generator=f.live.FROZEN,
                        order_sha=f.bank.digest(prefix))
            dense = dict(extra=len(prefix),rows=f.bank.digest(np.r_[fit,prefix]),sha=f.live.FROZEN)
            (d/"plan.json").write_text(json.dumps(info))
            (d/"Dense4096/run.json").write_text(json.dumps(dense))
            with patch.object(f,"P",base), patch.object(f.expand,"layout",return_value=(pool,groups)), \
                    patch.object(f.bank,"training_rows",return_value=(fit,np.r_[fit,pool],held)):
                ids,_ = f.eligible(base,base)
                self.assertEqual(len(ids),34930)
                np.testing.assert_array_equal(ids,pool[len(prefix):])
                prev = None
                for budget in (8,16384,-1):
                    parts = f.chunks(ids,budget)
                    if budget==16384:
                        self.assertEqual(len(parts),65)
                    if prev:
                        for (i,a),(j,b) in zip(prev,parts):
                            self.assertEqual(i,j)
                            np.testing.assert_array_equal(a,b)
                    prev = parts
                with self.assertRaises(ValueError):
                    f.chunks(ids,129)
                groups[held] = 0
                with self.assertRaisesRegex(ValueError,"held logs"):
                    f.eligible(base,base)

    def test_live_slots_and_replay(self):
        noise = np.random.default_rng(f.KEY).normal(size=(16,8,3))
        def decode(j,z):
            self.assertEqual(j//2,z)
            return noise[j]
        recorder = f.Capture()
        f.live.select_plan(np.zeros((1,1760)),recorder,16,decode)
        np.testing.assert_array_equal(noise,recorder.plans)
        calls = []
        def oracle(task):
            calls.append(len(task[1]))
            return task[1][:,:,1]
        f.replay(12,noise,True,oracle)
        self.assertEqual(calls,[16,16,1,1,1])
        with self.assertRaises(AssertionError):
            f.replay(12,noise,True,lambda job: oracle(job)/len(job[1]))
        with self.assertRaises(AssertionError):
            recorder.choose(None,noise[None],f.REQUESTS[::-1][None])

    def test_raw_and_score_integrity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ids = np.arange(8)*2
            g = np.arange(16)//3
            p = np.ones((8,16,8,3))
            y = np.ones((8,16,9))
            y[...,8] = f.REQUESTS
            raw = folder/"raw-0.npz"
            scored = folder/"score-0.npz"
            f.expand.store(raw,row=ids,key=f.KEY,requests=f.REQUESTS,archive=f.live.ARCHIVE,
                           plans=p,plans_sha=f.bank.digest(p))
            def write_y():
                f.expand.store(scored,row=ids,raw_sha=f.expand.sha(raw),outcome_sha=f.bank.digest(y),
                               y=y,checked=True)
            write_y()
            with patch.object(f,"eligible",return_value=(ids,g)):
                got = f.load(folder,folder,folder,8)
                for x,z in zip(got,(ids,p,y,g[ids])):
                    np.testing.assert_array_equal(x,z)
                with self.assertRaises(AssertionError):
                    f.read(folder,0,ids[::-1])
                with raw.open("ab") as h:
                    h.write(b"x")
                with self.assertRaisesRegex(ValueError,"raw digest"):
                    f.load(folder,folder,folder,8)
                scored.unlink()
                y[0,0,0] = 0.
                write_y()
                with self.assertRaises(AssertionError):
                    f.load(folder,folder,folder,8)


if __name__=="__main__":
    unittest.main()
