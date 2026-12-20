"""CPU tests for new decisions, prior arm checks and paired output."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import delivery as d


class DeliveryTests(unittest.TestCase):
    def test_decisions(self):
        ctx = np.ones((1, 28, 1536), "f")
        obs = np.ones((1, 1760), "f")
        def score(x, blocks, *plans):
            self.assertIs(x, obs)
            self.assertIs(blocks, ctx)
            if not plans:
                return np.arange(8)[None]
            p, z = plans
            self.assertEqual(p.shape, (1, 16, 8, 3))
            self.assertEqual(z.shape, (1, 16))
            return p[..., 0, 0]
        h = d.Decision(SimpleNamespace(scores=score), ctx)
        for k, expected in [(1, 7), (16, 3)]:
            calls = []
            def decode(i, z):
                calls.append(z)
                return np.full((8, 3), -abs(i-6))
            p, z, _, j = d.live.select_plan(obs, h, k, decode)
            self.assertEqual(len(calls), k)
            self.assertEqual(z, expected)
            self.assertEqual(j, 6 if k == 16 else 0)
            self.assertEqual(p[0, 0], -abs(j-6))
        with self.assertRaises(ValueError):
            d.Decision(SimpleNamespace(scores=lambda *_: np.zeros((1, 9))), ctx).intent(obs)

    def test_slots(self):
        a = dict(z=np.zeros((6, 2)), chosen=np.zeros((6, 2)), k=16,
                 y=np.zeros((6, 2, 9)), plans=np.zeros((6, 2, 8, 3)))
        alt = dict(a, chosen=np.zeros((6, 2)))
        alt["chosen"][0, 0] = 1
        self.assertEqual(d.same_slots(a, alt)["matched_pairs"], 11)
        alt["y"] = np.ones_like(a["y"])
        with self.assertRaises(AssertionError):
            d.same_slots(a, alt)

    def test_paired_readback(self):
        from assess import cache
        with TemporaryDirectory() as t, patch.object(d, "PROOFS", Path(t)), \
                patch.object(d, "Predictor", return_value=SimpleNamespace(signature="demo")):
            root = Path(t)
            rows = np.arange(256)
            logs = rows % 13
            z = np.zeros((256, 2), int)
            y = np.ones((256, 2, 9))
            y[..., 8] = 0
            y[::5, :, [0, 1, 7]] = 0
            ci = cache.ci_fn(logs)
            archived = ci(cache.metrics(y, z))
            (root/"design").mkdir()
            np.save(root/"design/group.npy", logs)
            np.save(root/"design/split.npy", np.ones(256))
            refs = {}
            for tag, names in [("D0", ["D0", "FullR", "V3"]), ("A", ["A"]), ("IL", ["IL"])]:
                path = root/"view/direct"/tag
                path.mkdir(parents=True)
                np.savez(path/"scores.npz", sha=d.live.ARCHIVE, row=rows, keys=d.live.KEYS,
                         names=names, z=np.zeros((256, len(names)), int),
                         y=np.repeat(y[:, None], len(names), axis=1))
                refs.update({n: {k: v for k, v in archived.items() if tag == "D0" or
                                 k not in ("W", "WS", "W90")} for n in names})
            proof = {}
            for arm, k in [("mse", 1), ("rank", 1), ("direct", 1), ("mse", 16), ("direct", 16), ("rank", 16),
                           ("token_mse", 16), ("global_mse", 16)]:
                key = f"{arm}-{k}"
                path = root/"main/live"/key
                path.mkdir(parents=True)
                arr = dict(row=rows, keys=d.live.KEYS, digest="demo", sha=d.live.ARCHIVE,
                           z=z, native=z, chosen=z, elapsed=z, k=k, arm=arm, world=1)
                p = np.zeros((256, 2, 8, 3))
                np.savez(path/"part-0.npz", rank=0, plans=p, **arr)
                np.savez(path/"scores.npz", y=y, **arr)
                proof[key] = dict(digest="demo", plan_sha256=hashlib.sha256(p.tobytes()).hexdigest(),
                                  score_sha256=hashlib.sha256((path/"scores.npz").read_bytes()).hexdigest())
                refs[key] = archived
            (root/"integrity.json").write_text(json.dumps(proof))
            (root/"paired.json").write_text(json.dumps(dict(levels=refs)))
            a = SimpleNamespace(z=root, p1=root, out=root/"main/live/token_mse-16", models=None,
                                output=root/"compare.json", other=[root/"main/live/global_mse-16"])
            d.compare(a)
            res = json.loads(a.output.read_text())
            self.assertEqual(res["generated"], 8192)
            self.assertEqual(res["new_minus"]["global_mse-16"]["S"], [0, 0, 0])
            self.assertEqual(res["shared"]["mse-16__rank-16"]["matched_pairs"], 512)
            a.output = root/"previous.json"
            d.previous(a)
            old = json.loads(a.output.read_text())
            for k in ("1", "16"):
                for metric in ("union_gain", "other_key_gain"):
                    self.assertEqual(old["budgets"][k]["diagnostic"][metric], [0, 0, 0])
            proof["mse-16"]["score_sha256"] = ""
            (root/"integrity.json").write_text(json.dumps(proof))
            with self.assertRaisesRegex(ValueError, "old archive hash"):
                d.compare(a)


if __name__ == "__main__":
    unittest.main()
