"""Construct the paired floor intervention. Its random source is identical to 'relative'."""

import argparse
import hashlib
from pathlib import Path
import tempfile
import importlib.util

spec = importlib.util.spec_from_file_location(
    "relative_driver", Path(__file__).with_name("relative_driver.py")
)
relative_driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relative_driver)


def create(dst):
    base = Path(__file__).resolve().parent
    dst.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        relative_driver.make(base, src)
        for filename, sha, edits in [
            (
                "train_pairs.py",
                "1161cd7a7cbbe8361473313ffb7dd6fd33ceeef3d89484616de2408d32e6d345",
                [
                    ("stabilizer=0.0001,", "stabilizer=0.0001,\n        floor=0.2,"),
                    (
                        "(r.std(-1, keepdims=True) + 0.0001)",
                        "(np.maximum(r.std(-1, keepdims=True), 0.2) + 0.0001)",
                    ),
                ],
            ),
            (
                "audit_training.py",
                "2163c92bd1b9b6cf8d03b61b325b00ee0337d8a236a0a304fab8c5f0fe2b02bd",
                [
                    (
                        'cfg["stabilizer"]==1e-4',
                        'cfg["floor"]==.2 and cfg["stabilizer"]==1e-4',
                    ),
                    (
                        "adv=centered/(np.sqrt((centered**2).mean(axis=3,keepdims=True))+.0001)",
                        "scale=np.sqrt((centered**2).mean(axis=3,keepdims=True))\n            adv=centered/(np.where(scale<.2,.2,scale)+.0001)",
                    ),
                    (
                        "fixed_cosine=similarity(g,fixed),",
                        "fixed_cosine=similarity(g,fixed),\n                floor_used=scale<.2,\n                floor_active=(scale<.2)&(scale>1.e-12),",
                    ),
                ],
            ),
            (
                "protocol.md",
                "8b60b810d8d33c1bce279a636bfddef01b761929ca167444d8c80f5676448244",
                [],
            ),
        ]:
            text = (src / filename).read_text()
            assert hashlib.sha256(text.encode()).hexdigest() == sha
            for old, new in edits:
                assert text.count(old) == 1
                text = text.replace(old, new)
            if filename.endswith(".py"):
                compile(text, filename, "exec")
            else:
                text = (base / "extension.md").read_text()
            f = dst / filename
            if f.exists():
                assert f.read_text() == text
            else:
                f.write_text(text)
            print(filename, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    create(p.parse_args().destination)
