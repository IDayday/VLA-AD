"""Small CPU examples. No existing jobs or measurements are touched."""
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import probe34 as p


def inputs(n):
    z = np.broadcast_to(np.array(p.REQUESTS)[None, :, None], (n, 2, 8))
    one = np.ones_like(z, float)
    return dict(score=.92*one, passed=one.copy(), actual=z.copy(),
                mid_known=one.astype(bool), mad_v0=one, drop2=one, nc=one, dac=one, ttc=one, comfort=one, progress=one,
                source_state_velocity=one.copy(), known=one.copy(), success=one.copy(),
                decel=(z==3), speed_delta=-(z==3).astype(float)*2,
                near_request=0*one, margin_known=one)


def panel():
    y = np.zeros((4, 8, 2, 9))
    y[..., 0] = .95
    y[..., 7] = 1
    y[..., 8] = np.arange(8)[None, :, None]
    y[3, 3, :, 0] = .8
    return SimpleNamespace(multi=np.array([1,0,1,1], bool), support=np.ones((4,8), bool),
                           rows=np.array([20,10,30,40]), old=dict(audit=y),
                           logs=np.array([12,12,13,13]))


class Probe(unittest.TestCase):
    def test_no_training_rows_and_frozen_witness(self):
        tab = panel()
        split = np.ones(41)
        split[20] = 0
        pos, cuts, high = p.cohorts(tab, split)
        np.testing.assert_array_equal(pos, [2, 3])
        np.testing.assert_array_equal(cuts["dual_w"], [True, True])
        np.testing.assert_array_equal(cuts["dual_w90"], [True, False])
        self.assertEqual(high.shape, (2,2,2))
        self.assertEqual(p.PAIRS[:8], tuple((1, k) for k in p.KEYS))
        self.assertEqual(p.PAIRS[8:], tuple((3, k) for k in p.KEYS))

    def test_deceleration_collapse_unknown_and_gate(self):
        cur, ref = inputs(1), inputs(1)
        cur["decel"][:,0] = True
        cur["success"][:,0] = 0
        cur["actual"][:,0] = 3
        cur["known"][0,0,-1] = 0
        cur["passed"][0,1,0] = 0
        out = p.counters(cur, ref, np.ones((1,2,2),bool))
        s, t, g = (out[k] for k in ("slot","pair","scene"))
        self.assertEqual(s["phys_definite_loss"].sum(), 7)
        self.assertEqual(s["phys_unknown_loss"].sum(), 1)
        self.assertEqual(s["high_wrong"].sum(), 8)
        self.assertEqual(t["decel_diff"].sum(), 0)
        self.assertEqual(t["physical"].sum(), 0)
        self.assertEqual(t["upper"].sum(), 1)
        self.assertEqual(s["phys_pass"].sum(), 7)
        self.assertTrue(g["phys_pass_hist"][0,1,7])
        self.assertFalse(g["physical_both_requests_any"][0])
        self.assertTrue(g["base_physical_both_requests_repeat"][0])

    def test_label_only_and_score_only(self):
        cur, ref = inputs(1), inputs(1)
        cur["actual"][0,0,0] = 5
        cur["score"][0,1,2] = .6
        s = p.counters(cur, ref, np.ones((1,2,2),bool))["slot"]
        self.assertEqual(s["lost_W90"].sum(), 2)
        self.assertEqual(s["high_wrong_kept"].sum(), 1)
        self.assertEqual(s["lost_physical"].sum(), 0)
        self.assertEqual(s["lost_phys_high"].sum(), 1)

    def test_midpoint_continuous_and_g_join(self):
        states = np.zeros((3,41,11))
        states[:,:,3] = 5
        states[1,:,3] -= np.arange(41)/10
        states[2,20,3] = np.nan
        c = p.continuous(states)
        np.testing.assert_allclose(c["mad_v0"], [0,2,0])
        np.testing.assert_array_equal(c["drop2"], [0,2,0])
        np.testing.assert_array_equal(c["mid_known"], [True,True,False])
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "private/seed901931/evaluation/dev/G1/epoch15"
            folder.mkdir(parents=True)
            np.savez(folder/"scores.npz", row=[40,30], audit=[7,2])
            args = SimpleNamespace(seed=901931,panel="dev",arm="G1",epoch=15)
            np.testing.assert_array_equal(p.old_audit(args,Path(d),panel(),[2,3]),[2,7])

    def test_link_to_two_old_misses(self):
        t = panel()
        pos, _, old = p.cohorts(t, np.ones(41))
        y = t.old["audit"][pos].copy()
        y[0,1,:,0] = .50
        cur, ref = inputs(len(pos)), inputs(len(pos))
        cur["actual"][0,0] = 3
        c = p.linked(y, old, cur, ref)["scene"]
        self.assertEqual(c["blank_n"].sum(), 1)
        self.assertEqual(c["not_blank_n"].sum(), 4)
        self.assertEqual(c["blank_D0_W90_any"].sum(), 1)
        self.assertEqual(c["blank_now_W90_any"].sum(), 0)
        self.assertEqual(c["blank_now_physical_any"].sum(), 1)

    def test_private_resume_and_cpu_join(self):
        from types import ModuleType
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"OUT34": d, "P1": d}):
            (Path(d) / "design").mkdir()
            np.save(Path(d) / "design" / "split.npy", np.ones(41))
            args = SimpleNamespace(panel="dev", arm="E", seed=901931, epoch=15,
                                   aggregate_only=False, link_old=False, workers=1, ckpt=Path("dummy"))
            io = ModuleType("io33")
            io.retry_io = lambda f: f()
            calls = ModuleType("calls33")
            calls.event = lambda *_: None
            with patch.dict(sys.modules, {"io33":io, "calls33":calls}):
                import panels
                def fake(tab, todo, folder, ckpt, workers):
                    for row in todo:
                        np.savez(folder/f"{row}.npz", **{k:v[0] for k,v in inputs(1).items()})
                def frozen(_):
                    model = panel()
                    model.group = panels.PanelGroup.__get__(model)
                    return model
                with patch.object(panels, "PanelGroup", panels.Panel.group, create=True), \
                     patch.object(panels, "Panel", frozen), patch.object(p, "decode", fake):
                    self.assertEqual(p.run(args), 75)
                    self.assertEqual(p.run(SimpleNamespace(**{**vars(args), "arm":"D0","epoch":0})), 0)
                    args.aggregate_only = True
                    self.assertEqual(p.run(args), 0)
                    out = Path(d) / "public/probe/dev-s901931-E-e15.json.gz"
                    with gzip.open(out) as f:
                        r = json.load(f)
                    self.assertEqual(r["logical_calls"], 48)
                    self.assertEqual(r["populations"]["multi"], 3)
                    self.assertFalse("row" in r["slot"][0])
                    self.assertEqual(r["slot"][0]["sums"]["W90"], [[1.]*8]*2)
                    self.assertEqual(p.run(args), 0)


if __name__ == "__main__":
    unittest.main()
