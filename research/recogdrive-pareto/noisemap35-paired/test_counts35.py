"""Small deterministic CPU tests for command pairing and denominators."""
import os
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from panel35 import select, cuts
from sampler35 import noise_tape, LAWS, factors
from counts35 import accumulate, joint, paired_fields, paired, held
from queue35 import tasks


def fake_pack(shape):
    d={k:np.zeros(shape) for k in ("decel","speed_delta","drop2","mad_v0","clip_frac")}
    d.update({k:np.ones(shape) for k in
              ("source_state_velocity","success","passed","known","mid_known","score","progress","nc","dac","ttc","comfort")})
    d["actual"]=np.broadcast_to(np.array([1,3])[:,None],shape).copy()
    d["decel"][...,1,:]=1
    d["speed_delta"][...,1,:]=-2
    d["plans"]=np.zeros((*shape,8,3))
    d.update({k:np.zeros((*shape,5)) for k in ("raw_sigma","step_std","noise_clip_frac","step_in_mse")})
    return d


class TestCounts(unittest.TestCase):
    def test_panel(self):
        split=np.array([0,0,0,0,0,1])
        log=np.array([0,0,1,1,1,0])
        s=np.ones((6,8),bool)
        s[0,3]=False
        mask=np.ones((6,3),bool)
        mask[2,0]=False
        p=select(split,log,s,mask,np.zeros((6,3,2)),[3,4])
        self.assertEqual(p["rows"].tolist(),[0,1,2])
        self.assertEqual(cuts(p)["anchor_dual"].sum(),1)
        self.assertEqual(cuts(p)["witness_outside"].sum(),1)

    def test_joint(self):
        y=np.ones((2,2,8),dtype=bool)
        y[1,:,:]=0
        y[1,:,0]=1
        j=joint(y)
        self.assertEqual(j["cross"].tolist(),[56,0])
        self.assertEqual(j["same"].tolist(),[8,1])
        y[1,1,0]=False
        y[1,1,5]=True
        self.assertEqual(joint(y)["cross"][1],1)
        self.assertEqual(joint(y)["same"][1],0)
        self.assertEqual(joint(y)["hist"].shape,(2,2,9))

    def test_keys(self):
        noise=noise_tape(88)
        self.assertEqual(noise.shape,(2,8,6,8,3))
        self.assertTrue(np.array_equal(noise[0],noise[1]))
        self.assertFalse(np.array_equal(noise[0],noise_tape(89)[0]))
        self.assertEqual([factors(s,.04,.0001,1.) for s in LAWS],
                         [(.04,None),(.0001,1.),(.0001,None),(.04,1.),(.0001,1.)])

    def test_fields(self):
        p=fake_pack((3,5,2,8))
        p["actual"][0,0,0,:]=3
        p["known"][1,0,0,:]=0
        p["score"][2,0,1,1:]=.89
        p["plans"][:,0,...,0]=1
        d=paired_fields(p)
        self.assertEqual(d["W90"][0,0,0],0)
        self.assertEqual(d["phys_high"][0,0,0],8)
        self.assertEqual(d["phys_high"][1,0,0],0)
        self.assertEqual(d["upper_high"][1,0,0],8)
        self.assertEqual(d["phys_high_cross"][2,0],7)
        self.assertEqual(d["ade_to_deploy"][2,0,1],8)
        self.assertEqual(d["phys_high_and_train"][1,1,0],0)
        self.assertEqual(d["dv_gap"][2,1],16)
        table=accumulate(d,{"all":np.ones(3,bool)},np.array([2,2,3]))
        self.assertEqual([r["n"]for r in table],[2,1])
        self.assertEqual(table[0]["sums"]["response_numerator"],[16]*5)

    def test_public(self):
        import gzip, json
        import runner35
        with tempfile.TemporaryDirectory() as f:
            root=Path(f)
            (root/"private").mkdir()
            np.savez(root/"private/panel.npz",rows=[19],log=[2],anchor=[True],
                     witness=[False],dual_support=[True])
            self.assertEqual(paired(root,"D0"),75)
            path=runner35.row_path(root,"D0",19)
            path.parent.mkdir(parents=True)
            np.savez(path,**fake_pack((5,2,8)))
            self.assertEqual(paired(root,"D0"),0)
            with gzip.open(root/"public/paired/D0.json.gz") as z:
                d=json.load(z)
            self.assertEqual(d["logical_scores"],80)
            self.assertNotIn("plans",d["groups"][0]["sums"])
            self.assertNotIn("row",d["groups"][0])

    def test_schedule(self):
        q={key:args for role in ("cpu","device","late") for key,args,_ in tasks(role,2)}
        self.assertEqual(len(q),35)
        self.assertEqual(sum(k.startswith("factor-") for k in q),4)
        self.assertTrue(all(k in q for role in ("cpu","device","late") for _,_,deps in tasks(role,2) for k in deps))


if __name__=="__main__":
    unittest.main()
