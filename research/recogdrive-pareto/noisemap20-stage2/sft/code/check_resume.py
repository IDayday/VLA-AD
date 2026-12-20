"""Verify immutable restart inputs and resumed train records. No scoring or training."""
from pathlib import Path
import hashlib, json, argparse, math


def check(root, backup, name):
    d = json.loads((backup / (name + "-handoff.json")).read_bytes())
    f = backup / (name + "-resume.ckpt")
    numbered = backup / f"{name}-e{d['epoch']}-resume.ckpt"
    if numbered.is_file():
        f = numbered
    assert d["step"] == d["epoch"] * 665 and d["run"] == name
    assert f.stat().st_size == d["bytes"]
    h = hashlib.sha256()
    with f.open("rb") as inp:
        for block in iter(lambda: inp.read(4 * 1024**2), b""):
            h.update(block)
    assert h.hexdigest() == d["sha256"]
    task = root / "formal" / name
    lines = [json.loads(l) for l in (task / "progress.jsonl").read_text().splitlines()]
    at = [
        i
        for i, r in enumerate(lines)
        if r["phase"] == "epoch" and r["step"] == d["step"]
    ]
    assert len(at) == 1
    rows = lines[at[0] + 1 :]
    assert any(r["phase"] == "ready" and r["world"] == 8 for r in rows)
    first = next(r for r in rows if r["phase"] == "train")
    assert first["step"] == (d["step"] // 100 + 1) * 100
    assert first["epoch"] == d["epoch"] + 1 and first["lr"] == d["lr"]
    assert any(
        r["phase"] == "train" and r["step"] > d["step"] and math.isfinite(r["loss"])
        for r in rows
    )
    assert (
        "Restored all states from the checkpoint" in (task / "runner.log").read_text()
    )
    print(name, d["epoch"], d["step"], rows[-1]["step"], d["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("backup", type=Path)
    opts = p.parse_args()
    for run in ["B-71", "D0-71", "D10-37"]:
        check(opts.root, opts.backup, run)
