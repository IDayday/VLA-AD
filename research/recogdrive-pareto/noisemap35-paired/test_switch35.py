"""CPU-only fixtures with the real R33 reader, no NAVSIM or torch imports."""
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import switch35 as sw
import panels


def example(name):
    rows = np.array([4, 1, 3, 2])
    block = np.array([1, 3, 2, 1])
    z = block.copy()
    if name in ("E", "F", "G2"):
        z[1] = 1
    if name == "G2":
        z[2] = 1
    alt = np.where(z == block, 4, z)
    x = np.zeros((4,6,9), dtype=float)
    x[...,0] = .95
    x[...,7] = 1
    x[...,8] = z[:,None]
    y = x.copy()
    y[...,8] = alt[:,None]
    if name == "A":
        # At exactly .90 a disallowed high-score label still fails W90.
        y[0,:,8] = [1,1,1,3,4,4]
        y[0,:,0] = [.90,.80,.95,.95,.90,.95]
        y[0,:,7] = [1,1,0,1,1,0]
        x[0,1,8] = 5
    return dict(row=rows, blocked=block, z=z, alt_z=alt, live=x, alt_live=y)


class SwitchTests(unittest.TestCase):
    def test_joint_events(self):
        d = example("A")
        f = sw.fields(d, d["blocked"])
        for k,v in dict(post_blocked_pass90=[1,0,0,0,0,0],
                        changed_same_class=[1,0,1,0,0,0],
                        allowed_to_blocked=[0,1,0,0,0,0],
                        blocked_to_allowed_pass90=[0,0,0,1,1,0],
                        changed_both_W90=[0,0,0,0,1,0]).items():
            np.testing.assert_array_equal(f[k][0], v)
        np.testing.assert_allclose(f['post_S'], f['post_W_S']+f['post_wrong_pass_S']+f['post_fail_S'])
        np.testing.assert_array_equal(f["post_pass90"], f["post_allowed_pass90"] | f["post_blocked_pass90"])
        d["alt_live"][0,0,0] = np.nan
        with self.assertRaises(ValueError):
            sw.fields(d, d["blocked"])

    def test_paired_table(self):
        def data(k):
            d = example(k)
            return sw.fields(d, d['blocked'])
        t = sw.paired(data("A"), data("E"))
        self.assertEqual(t["post_W90_cur_only"][0].sum(),5)
        self.assertEqual(t["post_W90_both"][0].sum(),1)
        self.assertEqual(t["both_pre_blocked_n"][0].sum(),5)
        self.assertEqual(t["both_pre_blocked_n"][1].sum(),0)
        self.assertTrue((t["post_blocked_pass90_ref_only"][0] == [1,0,0,0,0,0]).all())

    def test_cache_cli(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            env = dict(P1=root, OUT32_A=str(base/"node-a"), OUT32_B=str(base/"node-b"),
                       OUT34=str(base/"g"), OUT35=str(base/"run"))
            mask = os.umask(0o077)
            self.addCleanup(os.umask,mask)
            with patch.dict(os.environ,env):
                design = base/"design"
                design.mkdir()
                support = np.ones((5,8),bool)
                support[2] = False
                np.save(design/"support.npy", support)
                np.save(design/"group.npy", [10,20,30,40,10])
                args = ["--panel","dev"]
                self.assertEqual(sw.main(args),75)
                for name in sw.BASE:
                    path = panels.root(panels.NODE[name])/"evaluation/dev"/name/("epoch00" if name=="D0" else "epoch20")
                    path.mkdir(parents=True)
                    np.savez(path/"scores.npz", **example(name))
                self.assertEqual(sw.main(args),0)
                self.assertEqual(sw.main(args+["--with-g"]),75)
                folder = base/"run/public/switch"
                self.assertFalse((folder/"dev-with-g.json.gz").exists())
                for name in sw.G:
                    path = base/"g/private/seed901931/evaluation/dev"/name/"epoch20"
                    path.mkdir(parents=True)
                    np.savez(path/"scores.npz", **{k:v[::-1] for k,v in example(name).items()})
                self.assertEqual(sw.main(args+["--with-g"]),0)
                def read(kind):
                    with gzip.open(folder/f"dev-{kind}.json.gz") as source:
                        return json.load(source)
                b, g = read("base"), read("with-g")
                self.assertNotIn("G1", b["arms"])
                self.assertIn("G1__G2", g["pairs"])
                self.assertEqual(g["coverage"][sw.WIT]["frames"],3)
                self.assertEqual(g["coverage"]["common_need"]["frames"],2)
                self.assertEqual(g["coverage"]["common_need_all"]["frames"],1)
                self.assertEqual(g["coverage"]["common_need_g"]["keys"],6)
                self.assertEqual(g["arm_coverage"]["E"]["own_already"]["frames"],1)
                self.assertEqual(g["pair_coverage"]["E__F"]["pair_need"]["frames"],2)
                for arm in g["arms"].values():
                    self.assertEqual(sum(r["n"] for r in arm if r["stratum"]=="all"),4)
                    for r in arm:
                        self.assertEqual(set(r),{"n","log","stratum","sums"})
                        self.assertEqual(len(r["sums"]["post_W90"]),6)
                self.assertEqual(sw.main(args),0)


if __name__ == "__main__":
    unittest.main()
