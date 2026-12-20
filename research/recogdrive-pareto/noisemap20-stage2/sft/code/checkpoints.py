"""Read back the preserved milestones and development winners. Private input only."""
from pathlib import Path
from hashlib import sha256
import argparse, json, os


def read(f):
    return json.loads(f.read_bytes())


def scan(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for label in ["A-19", "B-19", "B-37", "C-19", "D0-19", "neg-19", "D10-19", "High"]:
        root = Path(os.environ["QROOT" if label == "High" else "P1"])
        name = "D0-19" if label == "High" else label
        src = root / "sota" / name
        idx = read(src / "index.json")
        for epoch in sorted(set(idx["snapshots"])):
            matches = list(src.glob(f"epoch{epoch:03d}-step*-*.json"))
            assert len(matches) == 1, matches
            row = read(matches[0])
            assert row["epoch"] == epoch and row["step"] == epoch * 665
            file = src / row["file"]
            assert file == matches[0].with_suffix(".ckpt")
            stat = file.stat()
            assert stat.st_size == row["bytes"]
            dst = cache / (label + "-" + row["sha256"] + ".json")
            if dst.exists() and read(dst) == [row, stat.st_mtime_ns]:
                continue
            digest = sha256()
            with file.open("rb") as handle:
                for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
                    digest.update(chunk)
            assert file.stat().st_mtime_ns == stat.st_mtime_ns
            assert digest.hexdigest() == row["sha256"]
            dst.write_text(json.dumps([row, stat.st_mtime_ns]))
        print(label, "verified", len(idx["snapshots"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    scan(p.parse_args().cache)
