"""Synthetic CPU tests of frozen experiment contrasts, eligibility and costs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import types

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]/"noisemap37-recovery"))
import calibrate38 as cal
import freeze38 as fr
import export38 as ex
from recover37 import KINDS, ARMS as PREVIOUS


def scene(picks=(0,), *, valid=True):
    # Rows 0 and 5 are duplicates of the top two among broad8, never add twice.
    parent=np.ones((10,9))
    parent[:,0]=.91
    pick=np.array(picks,int)
    parent[pick,0]=.75
    parent[pick,5]=0.
    pilot=np.ones((8,9))
    pilot[:,0]=.91
    pilot[:2]=parent[[0,5]]
    f=dict(parent=parent,picks=pick,row=99,z=np.repeat([1,2],5))
    if not len(pick):
        return f,dict(empty=True),pilot
    n=len(pick)
    f.update(kind=np.full(n,"comfort"),scores=parent[pick],
             tracked=np.zeros((n,40,5)),valid=np.zeros(n,bool))
    tags=fr.BASE+(("D","Random") if valid else ())
    ids=np.tile(np.arange(n),len(tags))
    arms=np.repeat([fr.ARMS.index(tag) for tag in tags],n)
    y=f["scores"][ids]
    request=f["z"][pick[ids]]
    request[arms==fr.ARMS.index("X")]=3-request[arms==fr.ARMS.index("X")]
    severity=np.zeros((n,6))
    severity[:,2]=1.2
    g=dict(arm=arms,parent_index=ids,request=request,scores=y,
           boxes=np.zeros((len(ids),40,5)),radius=np.zeros(len(ids)),
           gain=np.ones(n),valid=np.full(n,valid),severity=severity,
           child_severity=severity[ids],symptom=np.full(n,2),
           pred_risk=np.full(len(ids),.8),base_risk=np.ones(n),
           sim_seconds=.1,extra_rescore=n,timers=np.array(["H","I"]),elapsed=np.array([.1,.2]))
    return f,g,pilot


def recover(g,tag,move=.1):
    m=g["arm"]==fr.ARMS.index(tag)
    g["scores"][m,0]=.98
    g["scores"][m,5]=1
    g["scores"][m,8]=g["request"][m]
    g["child_severity"][m,2]=.8
    g["boxes"][m,-1,0]=move


class Frozen(unittest.TestCase):
    def test_no_trigger(self):
        out={}
        ex.counts(out,*scene(()))
        b=out["budget/has90"]
        self.assertNotIn("timing",out)
        self.assertTrue((b["active"]==0).all())
        self.assertTrue((b["refill"]==4).all())
        self.assertTrue((b["eligible"]==16).all())
        np.testing.assert_allclose(b["mean16"],.91)

    def test_quota_no_spare_leakage(self):
        f,_,p=scene((0,1,2,5,6,7))
        full,_,_=scene(range(10))
        initial=np.vstack((p,f["parent"][[1,2,6,7]]))
        for mode in ex.POLICIES:
            a=ex.choose(mode,f,initial)
            self.assertEqual(a,ex.choose(mode,full,initial),mode)
            self.assertEqual(len(a),len({pos for pos,_,_ in a}))
            self.assertTrue(all(pos in range(4) and pos//2==k//5 and k%5<3
                                for pos,k,_ in a))
            if mode.startswith("duo_"):
                self.assertEqual(len(a),4)
                self.assertEqual(len({k for _,k,_ in a}),2)
        self.assertEqual(ex.choose("uncoveredH",f,initial),[])
        initial[:,0]=.8
        self.assertEqual(len(ex.choose("uncoveredH",f,initial)),4)

    def test_partial_replacement_and_fallback(self):
        f,g,p=scene((0,5),valid=False)
        recover(g,"H")
        recover(g,"H2")
        out={}
        ex.counts(out,f,g,p)
        b=out["budget/has90"]
        direct=ex.POLICIES.index("direct")
        self.assertEqual(b["active"][direct],2)
        self.assertEqual(b["fallback"][direct],2)
        self.assertEqual(b["distinct_strict"][direct],2)
        self.assertAlmostEqual(b["mean16"][direct],(.75*2+.98*2+.91*12)/16)
        duo=ex.POLICIES.index("duo_HD")
        self.assertEqual(b["strict"][duo],4)
        self.assertEqual(b["distinct_strict"][duo],2)
        self.assertEqual(b["fallback"][duo],2)
        self.assertEqual(b["executed"][duo],2)
        self.assertEqual(b["new_labels"][duo],1)
        self.assertEqual(out["rank1/all/pairs"]["both_n"][ex.PAIRS.index(("H","D"))],0)
        self.assertTrue((b["active"]+b["refill"]==4).all())

    def test_pairs_use_matched_denominators(self):
        out={}
        f,g,p=scene()
        recover(g,"D",.50)
        recover(g,"H2",.51)
        recover(g,"X")
        ex.counts(out,f,g,p)
        ex.counts(out,*scene(valid=False))
        c=out["rank1/comfort/pairs"]
        i=ex.PAIRS.index(("H","D"))
        self.assertEqual(c["both_n"][i],1)
        self.assertEqual(c["right_only"][i],1)
        self.assertEqual(c["diff_strict_II"][i],1)
        self.assertEqual(c["diff_strict_HH"][i],0)
        self.assertEqual(c["union_local"][i],1)
        self.assertEqual(c["local_HH"][i],0)
        self.assertAlmostEqual(c["best_gain"][i],.23)
        self.assertEqual(c["both_n"][ex.PAIRS.index(("I","H"))],2)
        a=out["rank1/sym2/arms"]
        self.assertEqual(a["proxy_down_real_down"][fr.ARMS.index("D")],1)
        self.assertEqual(a["child_match"][fr.ARMS.index("X")],1)
        self.assertEqual(a["original_match"][fr.ARMS.index("X")],1)
        self.assertEqual(out["timing"]["attempts"],2*len(fr.BASE)+2)
        self.assertEqual(out["rank1/70to90/parent"]["n"],2)

    def test_calibration_only_cal(self):
        archive=dict(picks=np.array([5]),slot=np.array([5]),kind=["NC"],
                     arm=np.array([PREVIOUS.index("P")]),gain=np.array([.50]))
        output={}
        services=dict(panel36=types.SimpleNamespace(read=lambda:dict(cal_rows=[2],rep_rows=[3])),
                      engine34=types.SimpleNamespace(put=lambda p,d:output.update(d),
                          save_array=lambda p,**kw:output.update(kw)))
        with patch.dict(sys.modules,services),patch.object(cal,"root",return_value=Path("/tmp")), \
             patch.object(cal,"load",return_value=archive) as read, \
             patch("export37.geometry",return_value={"track_proj":.20}):
            cal.calibrate("A10")
        read.assert_called_once_with("A10",2)
        beta=output["beta"]
        self.assertAlmostEqual(beta[KINDS.index("NC")],.5)
        self.assertAlmostEqual(beta[KINDS.index("DAC")],1.)
        k=["NC"]*3
        np.testing.assert_allclose(cal.dose(k,np.array([.1,.001,2]),beta,"rep"),[2.,3.,.25])
        np.testing.assert_allclose(cal.dose(k,np.array([.1,.001,2]),beta,"cal"),[1.,3.,.25])

    def test_safety_target_tick_and_uncovered(self):
        f,g,p=scene((0,))
        p[:,0]=.80
        f["parent"][:,0]=.80
        f["parent"][0,[0,1,5]]=[0.,0.,1.]
        f.update(kind=np.array(["NC"]),valid=np.array([True]),
                 scores=f["parent"][[0]],time=np.array([2.]),normal=np.array([[1.,0.]]),
                 yaw=0.,plan=np.zeros((10,8,3)))
        g["scores"][:]=f["scores"][0]
        g["plan"]=np.zeros((len(g["scores"]),8,3))
        h=g["arm"]==fr.ARMS.index("H")
        g["scores"][h,0]=.98
        g["scores"][h,1]=1.
        g["plan"][h,3,0]=.2
        g["boxes"][h,19,0]=.10
        g["boxes"][h,-1,0]=.65
        out={}
        ex.counts(out,f,g,p)
        m=out["rank1/safety/arms"]
        j=fr.ARMS.index("H")
        self.assertEqual(m["strict"][j],1)
        self.assertEqual(m["local_strict"][j],0)
        self.assertAlmostEqual(m["plan_proj"][j],.2)
        self.assertAlmostEqual(m["track_proj"][j],.10)
        self.assertAlmostEqual(m["err10"][j],0.)
        b=out["budget/no90"]
        self.assertEqual(b["newly90"][ex.POLICIES.index("uncoveredH")],1)
        self.assertEqual(b["newly90"][ex.POLICIES.index("fresh")],0)

    def test_tape_and_unit_axes(self):
        tape,u=fr.draws(108)
        self.assertEqual(tape.shape,(2,10,6,8,3))
        np.testing.assert_allclose(np.linalg.norm(u,axis=(1,2)),1.,atol=2e-7)
        np.testing.assert_array_equal(tape,fr.draws(108)[0])
        self.assertFalse(np.array_equal(tape[0],tape[1]))


if __name__=="__main__":
    unittest.main()
