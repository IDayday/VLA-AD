"""Reproduce epochs 51-59 without reading the epoch-60 boundary as a within-epoch LR."""

import argparse
from pathlib import Path
from unittest.mock import patch
import train_g


def main(src, arm):
    save = train_g.put
    work = src / "train" / arm
    if (work / "trace.json").exists():
        import json

        old = json.loads((work / "trace.json").read_bytes())
        if len(old) == 5985:
            assert (work / "rolling.pt").is_file()
            return
        assert len(old) < 5985

    def store(file, output):
        save(file, output)
        if file == work / "trace.json" and len(output) == 5985:
            assert output[-1]["epoch"] == 59 and (work / "rolling.pt").is_file()
            raise SystemExit(0)

    with patch.object(train_g, "put", store):
        train_g.train(src, arm, None)
    raise RuntimeError("Expected epoch 59 checkpoint")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("arm", choices=train_g.ARMS)
    args = ap.parse_args()
    main(args.src, args.arm)
