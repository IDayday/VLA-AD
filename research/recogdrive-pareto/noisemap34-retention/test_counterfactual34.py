"""CPU-only synthetic interface tests. No checkpoint or dataset needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import counterfactual34 as cf


def observation(old, target, safe=True):
    return dict(F=int(safe), S=float(safe), unsafe=int(not safe), old_known=1, target_known=1,
                old_pass=int(old and safe), target_pass=int(target and safe),
                old_hit=int(old), target_hit=int(target),
                old_alone=int(old and not target and safe),
                target_alone=int(target and not old and safe))


def pair(i=1):
    return dict(id=i, split="eval", log=3, noise_row=17, observed_edit=True, kind="switch",
                factor="lead", old=1, target=3,
                before={"row":1234}, after={"feature":"PRIVATE.pt","metric":"PRIVATE.xz"})


class Counterfactual(unittest.TestCase):
    def test_controls(self):
        old = observation(True,False)
        alt = observation(False,True)
        invalid = observation(True,False,False)
        a = [old,alt]
        self.assertEqual(cf.eligible("switch",a,[invalid,alt])["eligible"],1)
        self.assertEqual(cf.eligible("neutral",a,[invalid,alt])["eligible"],0)
        self.assertEqual(cf.eligible("neutral",a,a)["eligible"],1)
        self.assertEqual(cf.eligible("switch",a,a)["eligible"],0)
        self.assertEqual(cf.eligible("switch",a,[invalid,invalid])["eligible"],0)
        self.assertEqual(cf.eligible("switch",a,[invalid,observation(True,True)])["eligible"],0)
        u = cf.eligible("switch",a,[invalid,dict(alt,old_known=0)])
        self.assertEqual((u["unknown_witness"],u["eligible"]),(1,0))

    def test_common_keys_and_after_replay(self):
        draws = []
        def solve(side,z,k):
            draws.append((side,z,k))
            return np.array([side,z,k])
        def score(side,plans):
            return [observation(z==1,z==3,not (side and z==1)) for source,z,k in plans]
        r = cf.evaluate_pair(pair(),lambda side:1+2*side,solve,score,keys=(101,102))
        self.assertEqual(draws,[(0,1,101),(0,1,102),(1,3,101),(1,3,102),(1,1,101),(1,1,102)])
        self.assertEqual((r["generations"],r["simulations"]),(6,8))
        self.assertEqual((r["before_F"],r["stale_F"],r["after_F"]),(2,0,2))
        self.assertEqual((r["strict_switch"],r["unsafe_stale_rescued"]),(2,2))
        self.assertEqual(r["old_route_F"],0)
        r = cf.evaluate_pair(pair(),lambda side:1,solve,score,keys=(101,))
        self.assertEqual((r["route_changed"], r["forced_target_only"]),(0,1))
        r = cf.evaluate_pair(pair(),lambda side:2 if side else 1,solve,score,keys=(101,))
        self.assertEqual((r["generations"],r["simulations"]),(4,5))

    def test_exports_resume_and_missing(self):
        calls = []
        class Adapter:
            def __init__(self,*x): pass
            def witnesses(self,p):
                calls.append(("w",p["id"]))
                return {"eligible":int(p["id"]==1)}
            def model(self,p):
                calls.append(("m",p["id"]))
                return {"n_pairs":1,"before_S":3.}
        with TemporaryDirectory() as d:
            root = Path(d)
            a = SimpleNamespace(out=root,pairs=root/"pairs.jsonl",prepare=False,model="E",
                                epoch=15,seed=901931,checkpoint=None)
            export = root/"public/counterfactual/E-15-s901931.json"
            cf.run(a,Adapter)
            self.assertEqual(json.loads(export.read_text())["status"],"source_unavailable")
            a.pairs.write_text("\n".join(json.dumps(pair(i)) for i in [1,2]))
            a.prepare=True
            cf.run(a,Adapter)
            a.prepare=False
            cf.run(a,Adapter)
            cf.run(a,Adapter)
            self.assertEqual(calls,[("w",1),("w",2),("m",1)])
            self.assertNotIn("PRIVATE",export.read_text())
            t=json.loads(export.read_text())["counts"][0]["sums"]
            self.assertEqual((t["n_source"],t["n_pairs"],t["eligible"]),(2,1,1))
            for field in ({"observed_edit":False},{"split":"train"},{"after":{"row":32}}):
                a.pairs.write_text(json.dumps({**pair(),**field}))
                with self.assertRaises(ValueError): cf.dataset(a.pairs)


if __name__=="__main__":
    unittest.main()
