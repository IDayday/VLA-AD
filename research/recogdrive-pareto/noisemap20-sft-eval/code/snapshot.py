"""Export de-identified best-checkpoint metadata. Read immutable copies only."""
import argparse, json, os
from pathlib import Path
from retain import inspect, digest, load, root
from cadence import epochs, POLICY

sota = root / "sota"


def verify(name):
    folder = sota / name
    index = load(folder / "index.json")
    assert index["requested"] == list(epochs(200)) and not index["pending"]
    cfg = load(root / "formal" / name / "config.json")
    checked = set()
    for k, record in index["best"].items():
        path = folder / record["file"]
        assert path.parent == folder and not path.is_symlink()
        if path not in checked:
            assert inspect(path, record["epoch"], cfg["steps"]) == record["full"]
            assert digest(path) == record["sha256"]
            checked.add(path)
        if k != "val_loss":
            assert record["epoch"] in index["scored"]
        else:
            assert record["full"]
    return index


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    runs = {}
    for f in sorted(sota.glob("*/index.json")):
        runs[f.parent.name] = verify(f.parent.name)
        print(f.parent.name, "verified", flush=True)
    summary = dict(policy=POLICY, epochs=epochs(200), runs=runs)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
