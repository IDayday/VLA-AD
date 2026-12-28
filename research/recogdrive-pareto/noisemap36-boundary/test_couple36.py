"""Research-side unit checks. No weights, simulator, or private data."""
import unittest
import numpy as np
from couple36 import ARMS, broad, independent, tapes
from events36 import METRIC_KEYS
from export36 import counters
from panel36 import build, task_rows
from queue36 import jobs
from r36_boundary_pairs import scalar_pair
from replay36 import box, tracked_boxes
from types import SimpleNamespace


class TestDesign(unittest.TestCase):
    def test_preserve_detached_axes(self):
        d=np.random.default_rng(71).standard_normal((4,24))
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        def proxy(w,t):
            np.testing.assert_allclose((w.reshape(4,24)*d).sum(1),0,atol=1.e-12)
            self.assertEqual(t.shape,(4,8,3))
            return np.full(4,.04),np.array([.25,-.1,.001,0.])
        draws,meta=tapes(361,d,proxy,[True]*4)
        self.assertEqual(tuple(draws),ARMS)
        np.testing.assert_array_equal(draws["I"],independent(361))
        self.assertEqual(broad(361).shape,(8,6,8,3))
        for tag in ARMS[1:]:
            y=draws[tag]
            self.assertEqual(y.dtype,np.float32)
            np.testing.assert_array_equal(y[:,0,:4],y[:,1,:4])
            if tag!="H":
                np.testing.assert_array_equal(y[:,0,5],y[:,1,5])
                delta=(y[:,1,4]-y[:,0,4]).reshape(4,24)
                axis=meta[tag]["axis"]
                np.testing.assert_allclose(delta,(delta*axis).sum(1)[:,None]*axis,atol=6.e-7)
        self.assertAlmostEqual(meta["T10"]["gamma"][0],.1/(np.sqrt(2)*.25))
        self.assertEqual(meta["T05"]["gamma"][2],1.)
        for tag in ("T05","T10","T20","Q"):
            np.testing.assert_array_equal(draws[tag][3],draws["P"][3])

    def test_missing_events_keep_all_slots(self):
        y,_=tapes(12,np.zeros((4,24)),None,np.zeros(4,bool))
        for tag in ARMS[2:]:
            np.testing.assert_array_equal(y[tag],y["H"])
        y,_=tapes(12,np.ones((4,24)),lambda w,e:(np.zeros(4),np.ones(4)),[1,0,1,0])
        for tag in ARMS[2:]:
            np.testing.assert_array_equal(y[tag][1::2],y["H"][1::2])

    def test_no_target_cannot_create_boundary(self):
        y,m=tapes(3,np.ones((4,24)),lambda w,e:(np.zeros(4),np.ones(4)),[1]*4,[1,0,1,0])
        self.assertGreater(m["Q"]["k"][0],0)
        np.testing.assert_array_equal(y["Q"][1::2],y["P"][1::2])
        np.testing.assert_array_equal(m["Q"]["k"][1::2],np.zeros(2))

    def test_boundary_mass_and_sign(self):
        n=130000
        for s in (.2,-.2):
            x,y,k=scalar_pair(np.random.default_rng(21),np.full(n,.1),s,.05)
            for a in (x,y):
                self.assertLess(abs(a.mean()),.01)
                self.assertLess(abs(a.std()-1),.01)
            c,d=.1+s*x,.1+s*y
            self.assertLess(abs(np.mean((c*d<0)&(abs(c)<.05)&(abs(d)<.05))-2*k[0]),.003)

    def test_nonoverlap(self):
        g=np.repeat(np.arange(48),32)
        pool=build(np.zeros(len(g)),g,np.array([0,90]))
        a,b=pool["cal_rows"],pool["rep_rows"]
        self.assertFalse(set(g[a]) & set(g[b]))
        self.assertFalse(set(g[np.r_[a,b]]) & {0,2})
        for part in ("cal","rep"):
            self.assertEqual(len(task_rows(pool,part,0)[0]),128)
        j=list(jobs("cpu",1))+list(jobs("device",1))
        self.assertEqual(len(set(x[0] for x in j)),25)
        seen=set()
        for name,_,needs in j:
            self.assertTrue(set(needs)<=seen)
            seen.add(name)

    def test_aggregate_schema(self):
        y,meta=tapes(87,np.ones((4,24)),lambda w,e:(np.zeros(4),np.ones(4)),[1]*4)
        d={k:np.stack([meta[a][k] for a in ARMS]) for k in meta["P"]}
        d.update({"pair_"+k:np.zeros((8,4)) for k in METRIC_KEYS})
        d.update(scores=np.ones((8,4,2,9)),gain=np.ones(4),requests=np.ones(8),
                 pilot_scores=np.ones((8,9)),truth=np.zeros((8,4,2)))
        d.update(chain=np.zeros((8,4,2,6,8,3)),pilot_fault=np.zeros(4),final_clip=1.)
        out=counters(d)
        for k,count in dict(scenes=1,pairs=4,score16=16,f16=16).items():
            np.testing.assert_array_equal(out[k],np.full(8,count))
        self.assertEqual(out["projection"][0],0.)
        self.assertEqual(out["projection"][-1],4.)
        self.assertNotIn("row",out)

    def test_world_frame(self):
        np.testing.assert_allclose(box([[0,0],[5,0],[5,2],[0,2]]),[2.5,1,0,5,2])
        p=SimpleNamespace(half_width=1.,half_length=2.,rear_axle_to_center=1.5)
        state=np.zeros((4,41,11))
        state[1:,1:,2]=np.pi/2
        out=tracked_boxes(SimpleNamespace(_states=state,_vehicle_parameters=p))
        self.assertEqual(out.shape,(3,40,5))
        np.testing.assert_allclose(out[1,4],[0.,1.5,np.pi/2,4.,2.],atol=1.e-10)


if __name__=="__main__":
    unittest.main()
