"""python -B test_swap.py    The real CPU round trip is skipped without PyTorch."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import swap_router as mod


class TestSwap(unittest.TestCase):
    dims = {**mod.ROUTER, mod.INTENT: (9, 384), "agent.other": ()}

    def fake(self):
        return {k: SimpleNamespace(shape=s, dtype="fp32") for k, s in self.dims.items()}

    def test_only_router(self):
        a, b = self.fake(), self.fake()
        result = mod.combine(a, b)
        self.assertEqual(len(mod.ROUTER), 6)
        for k in self.dims:
            self.assertIs(result[k], (b if k in mod.ROUTER else a)[k])
            self.assertIsNot(a[k], b[k])

    def test_reject(self):
        for field, value in [("dtype", "fp16"), ("shape", (1,))]:
            a, b = self.fake(), self.fake()
            setattr(b["agent.other"], field, value)
            with self.assertRaises(ValueError):
                mod.combine(a, b)
        a, b = self.fake(), self.fake()
        del b[mod.INTENT]
        with self.assertRaises(ValueError):
            mod.combine(a, b)
        for d in a, b:
            del d[next(iter(mod.ROUTER))]
            d[mod.INTENT] = self.fake()[mod.INTENT]
        with self.assertRaises(ValueError):
            mod.combine(a, b)

    def test_archive(self):
        with TemporaryDirectory() as d:
            folder = Path(d) / "sota/D0-19"
            folder.mkdir(parents=True)
            (folder / "epoch020-step13300-full.json").write_text(
                json.dumps(dict(sha256=mod.PINS["D0"])))
            ckpt = folder / "epoch050-step33250-full.ckpt"
            ckpt.write_bytes(b"test")
            sha = mod.digest(ckpt)
            ckpt.with_suffix(".json").write_text(json.dumps(
                dict(file=ckpt.name, epoch=50, step=33250, bytes=4, sha256=sha)))
            self.assertEqual(mod.archive(Path(d), "D0", 19, 50), (ckpt, sha))
            with self.assertRaises(ValueError):
                mod.archive(Path(d), "high", 19, 50)
            ckpt.write_bytes(b"oops")
            with self.assertRaises(ValueError):
                mod.archive(Path(d), "D0", 19, 50)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_torch(self):
        import torch
        a = {k: torch.zeros(s) for k, s in self.dims.items()}
        b = {k: torch.ones(s) for k, s in self.dims.items()}
        with TemporaryDirectory() as d:
            out = Path(d) / "test.ckpt"
            mod.publish(a, b, out, {})
            result = torch.load(out, map_location="cpu", weights_only=True)
            self.assertEqual(set(result), {"state_dict", "evaluation_only", "source"})
            self.assertEqual(out.stat().st_mode & 0o777, 0o400)
            with self.assertRaises(FileExistsError):
                mod.publish(a, b, out, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
