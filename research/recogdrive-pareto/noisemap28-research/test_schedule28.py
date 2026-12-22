import json
import unittest
import numpy as np
from schedule28 import Schedule, from_split


class TestSchedule(unittest.TestCase):
    def test_full_budget_and_tail(self):
        p = Schedule(np.arange(85109))
        self.assertEqual((p.per_epoch,p.extra,p.steps,p.feedback),(1330,11,26600,27238400))
        previous = set()
        for epoch in range(p.epochs):
            r = p.epoch_rows(epoch)
            self.assertEqual(len(set(r[-1])),64)
            counts = np.bincount(r.ravel())
            self.assertEqual((counts.min(),counts.max()),(1,2))
            bonus = set(np.flatnonzero(counts==2))
            self.assertEqual(len(bonus),11)
            self.assertFalse(bonus&previous)
            previous |= bonus

    def test_ddp_and_resume(self):
        p = Schedule(np.arange(17),epochs=123,batch=8,group=16)
        s = json.loads(json.dumps(p.state(209)))
        all_steps = list(p.batches())
        self.assertEqual(len(all_steps),369)
        self.assertEqual(len(set(np.concatenate([q[2] for q in all_steps]))),p.steps*p.batch)
        for expected,parts in zip(all_steps[209:],zip(*(p.batches(rank,4,p.resume(s)) for rank in range(4)))):
            self.assertEqual([x[0] for x in parts],[expected[0]]*4)
            for j in (1,2):
                np.testing.assert_array_equal(expected[j],np.concatenate([x[j] for x in parts]))
        self.assertEqual(list(p.batches(start=p.steps)),[])
        for other in [dict(s,scored=0),dict(s,schedule={}),dict(s,done=1000)]:
            with self.assertRaises(ValueError):
                p.resume(other)
        with self.assertRaises(ValueError):
            next(p.batches(world=3))

    def test_nonoverlap(self):
        logs = np.repeat(np.arange(101),100)
        split = (logs>=100).astype(int)
        train = from_split(split,logs,"full")
        self.assertEqual(len(train),10000)
        fit = from_split(split,logs,"fit")
        self.assertEqual(len(fit),8000)
        self.assertEqual(len(set(logs[fit])&set(logs[np.setdiff1d(train,fit)])),0)
        pilot = from_split(split,logs,"pilot")
        self.assertEqual(len(pilot),7952)
        p = Schedule(pilot)
        np.testing.assert_array_equal(p.epoch_rows(0)[0],np.random.default_rng(901931).permutation(pilot)[:64])
        split[1] = 1
        with self.assertRaises(ValueError):
            from_split(split,logs,"full")

    def test_even_and_small(self):
        for n in range(8,25):
            p = Schedule(np.arange(n),batch=8,epochs=4)
            for e in range(p.epochs):
                r = p.epoch_rows(e)
                self.assertEqual(len(np.unique(r)),n)
                self.assertTrue(all(len(set(batch))==8 for batch in r))
        with self.assertRaises(ValueError):
            Schedule(np.zeros(100,dtype=int))


if __name__=="__main__":
    unittest.main()
