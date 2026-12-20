"""Reproduce the IL extraction test before comparing current RL weights."""

import os
import json
import argparse
from pathlib import Path
from extract_reference import sha


def verify(d):
    src = Path(os.environ["P1"]) / "il-test/scores-0.json"
    dst = d / "publishedIL/scores-0.json"
    x, y = [json.loads(p.read_bytes()) for p in (src, dst)]
    assert len(x) == len(y) == 768 and [i for i, _ in x] == [i for i, _ in y]
    err = max(abs(v - t[k]) for (_, s), (_, t) in zip(x, y) for k, v in s.items())
    report = dict(
        rows=len(x),
        max_error=err,
        same=sum(s == t for (_, s), (_, t) in zip(x, y)),
        source=sha(src),
        candidate=sha(dst),
    )
    assert err == 0 and report["same"] == 768 and sha(src) == sha(dst)
    d.joinpath("aligned.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)
