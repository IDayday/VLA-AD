"""Synthetic forced-grid analysis, paired log aggregation and panel identity."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import eval28


def fake(step,forced):
    ids = np.arange(4)
    meta = dict(keys=eval28.KEYS,panel="dev",arm="iid",step=step,
                sha=eval28.ARCHIVE,forced=forced)
    pi = np.eye(8)[[step,0,0,0]]
    # At step 0 all requests pass and have progress 0, except z=1 with progress .6.
    # At step 1 both z=0 and z=1 gain .12 in progress. First scene changes request.
    ep = np.zeros((4,6,8))
    ep[:,:,1] = .6
    ep += .12*step
    grid = np.ones((4,6,8,9))
    grid[...,3] = ep
    grid[...,0] = (5*ep+7)/12
    grid[...,8] = np.arange(8)
    one = grid[ids,:,pi.argmax(1)][:,:,None]
    y = np.concatenate((one,grid),2) if forced else one
    return dict(meta=np.array(json.dumps(meta)),pi=pi,y=y,row=ids,batch_error=np.array(0.))


class EvalTest(unittest.TestCase):
    def test_retention_distinguishes_loss_from_rediscovery(self):
        before,after = fake(0,True),fake(0,True)
        before["y"][0,:4,1,0] = .95
        after["y"][0,3:,1,0] = .91
        after["y"][0,0,2,8] = 3
        d = eval28.retention(after,before)
        for name,expected in [("slot90_lost",3/48),("slot90_added",2/48),
                              ("any90_kept",1/8),("repeat90_lost",1/8),("stableW_lost",1/8)]:
            np.testing.assert_allclose(d[name],[expected,0.,0.,0.])

    def test_paired_report(self):
        for forced in (True,False):
            with tempfile.TemporaryDirectory() as tmp,patch.object(
                eval28,"panel",return_value=np.arange(4)
            ),patch.object(eval28,"design",return_value=np.array([1,2,2,2])),patch.object(
                sys,"path",sys.path.copy()
            ):
                dirs = [Path(tmp)/name for name in ("before","after")]
                for step,folder in enumerate(dirs):
                    folder.mkdir()
                    np.savez(folder/"scores.npz",**fake(step,forced))
                eval28.report(SimpleNamespace(out=dirs[1],reference=[dirs[0]]))
                report = json.loads((dirs[1]/"report.json").read_text())
                self.assertEqual(report["evaluation_scores"],4*6*(9 if forced else 1))
                d = report["paired"][0]["delta"]
                self.assertAlmostEqual(d["S"][0],17.5)
                self.assertAlmostEqual(d["changed"][0],50.)
                self.assertAlmostEqual(d["W"][0],0.)
                if forced:
                    for key in ("G_grid","J"):
                        self.assertAlmostEqual(d[key+"_execution"][0],5.)
                        self.assertAlmostEqual(d[key+"_route"][0],12.5)
                        self.assertAlmostEqual(d[key][0],17.5)
                else:
                    self.assertNotIn("G_grid",d)

    def test_reject_changed_keys(self):
        src = fake(1,True)
        src["meta"] = np.array(json.dumps(dict(json.loads(src["meta"].item()),keys=[1])))
        with patch.object(sys,"path",[str(eval28.ROOT/"noisemap20-selector"),*sys.path]):
            with self.assertRaises(ValueError):
                eval28.measure(src)


if __name__=="__main__":
    unittest.main()
