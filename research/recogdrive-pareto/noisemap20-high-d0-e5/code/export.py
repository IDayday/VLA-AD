"""Assemble aggregate data for the first two pre-specified checkpoints."""
import json, os, sys
from pathlib import Path

p = Path(os.environ["P1"])
q = Path(os.environ["QROOT"])
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)


def read(f):
    return json.loads(f.read_text())


def write(name, obj):
    (dest / (name + ".json")).write_text(
        json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n"
    )


sensitivity = {}
verified = {}
retention = {}
for e in [1, 5]:
    matched = q / f"matched/{e}"
    verified[e] = read(matched / "verified.json")
    retention[e] = read(matched / "retention.json")
    baseline = p / "epoch1/D0" if e == 1 else p / f"curves/{e}/D0-19"
    high = q / f"curves/{e}/D0-19"
    sensitivity[e] = {
        tag: read(path / "sensitivity.json")
        for tag, path in [("full", baseline), ("high", high)]
    }
    for label in (
        ["epoch1"] if e == 1 else ["summary", "full-report", "high-report", "train"]
    ):
        write(label, read(matched / (("summary" if e == 1 else label) + ".json")))
write("retention", retention)
write("sensitivity", sensitivity)
write("verified", verified)
