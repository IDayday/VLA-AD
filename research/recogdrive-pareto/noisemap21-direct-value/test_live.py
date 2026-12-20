"""CPU contract tests. No checkpoints, simulator or GPU needed."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

import live


class PlannerStub:
    def intent(self, obs):
        return np.array([6])

    def choose(self, obs, plans, requests):
        return plans[0,:,0,0].argmax(keepdims=True)


class LiveTests(unittest.TestCase):
    def test_budget_and_selected_raw_plan(self):
        obs = np.zeros((1,1760))
        obs[0,-5] = 1.
        for k in (1,8,16):
            calls = []

            def decode(slot, z):
                calls.append((slot,z))
                return np.full((8,3), 20-abs(slot-k//2))

            p,z,base,j = live.select_plan(obs, PlannerStub(), k, decode)
            self.assertEqual(len(calls), k)
            self.assertEqual(base,3)
            self.assertEqual(j,k//2)
            self.assertEqual(z,6 if k==1 else 4)
            np.testing.assert_array_equal(p,np.full((8,3),20))
            if k>1:
                np.testing.assert_array_equal(np.bincount([b for _,b in calls]), np.full(8,k//8))

    def test_bad_requests(self):
        with self.assertRaises(ValueError):
            live.decision(np.array([-1]),8)
        with self.assertRaises(ValueError):
            live.decision(np.array([2.5]),8)
        with self.assertRaises(ValueError):
            live.decision(np.array([0,1]),8)
        with self.assertRaises(ValueError):
            live.select_plan(np.zeros((1,1760)), PlannerStub(), 7, None)

    def test_join_and_reject_mixed_models(self):
        rows = np.array([2,3,0,7,6,4,1,5])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            def write(rank,digest):
                ids = rows[rank::3]
                z = np.repeat(ids[:,None],2,axis=1)
                np.savez(path/f"part-{rank}.npz", row=ids, keys=live.KEYS, rank=rank,
                         arm="direct", k=16, world=3, sha=live.ARCHIVE, digest=digest,
                         z=z, chosen=2*z, native=z, plans=np.zeros((len(ids),2,8,3)), elapsed=z)
            for rank in range(3):
                write(rank,"a")
            _, data = live.join(path,rows)
            np.testing.assert_array_equal(data["z"][:,0], rows)
            write(1,"b")
            with self.assertRaises(ValueError):
                live.join(path,rows)

    def test_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            for seed in live.SEEDS:
                np.savez(p/f"one-mse-{seed}.npz",sha=live.FROZEN)
            self.assertEqual(len(live.fingerprint(p,"mse",1)),64)
            np.savez(p/"one-mse-19.npz",sha=live.ARCHIVE)
            with self.assertRaises(ValueError):
                live.fingerprint(p,"mse",1)


if __name__ == "__main__":
    unittest.main()
