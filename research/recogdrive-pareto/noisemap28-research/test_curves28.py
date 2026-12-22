import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import numpy as np
import curves28 as c
from test_eval28 import fake


class CurveTest(unittest.TestCase):
    def test_trajectory(self):
        d = c.reduce_curve(np.arange(21).reshape(21,1))
        self.assertEqual(d["auc"][0],10)
        self.assertEqual(d["late"][0],18)
        with self.assertRaises(ValueError):
            c.reduce_curve(np.ones((20,1)))

    def test_reversal(self):
        with TemporaryDirectory() as work, patch.object(c.ev,"panel",return_value=np.arange(4)), \
                patch.object(c.ev,"design",return_value=np.array([1,1,2,3])):
            for k in ("global","local"):
                for epoch in c.EPOCHS:
                    path = Path(work)/k/f"epoch{epoch:02}"
                    path.mkdir(parents=True)
                    s = int((0<epoch<=10 and k=="global") or (epoch>10 and k=="local"))
                    sample = fake(s,epoch%5==0)
                    meta = json.loads(sample["meta"].item())
                    meta.update(epoch=epoch,arm=k,step=4*epoch,checkpoint=str(epoch))
                    sample["meta"] = json.dumps(meta)
                    np.savez(path/"scores.npz",**sample)
            root = Path(work)/"local"
            c.report(root,Path(work)/"global")
            pair = json.loads((root/"curve-vs-global.json").read_bytes())["paired"]
            self.assertLess(pair["S_first_half"][0],0)
            self.assertGreater(pair["S_late"][0],0)
            self.assertNotIn("J_auc",pair)
