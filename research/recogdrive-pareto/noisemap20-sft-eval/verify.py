"""Offline integrity and policy check for the preserved snapshot index."""
from pathlib import Path
import hashlib, json

p = Path(__file__).resolve().parent
assert __debug__
for line in (p / "files.sha256").read_text().splitlines():
    s, k = line.split("  ", 1)
    assert hashlib.sha256((p / k).read_bytes()).hexdigest() == s
m = json.loads((p / "summary.json").read_text())
assert m["policy"] == json.loads((p / "code/eval-defaults.json").read_text())
assert m["epochs"] == [1, 5, 20, 50, *range(100, 201, 10)]
assert len(m["runs"]) == 8
weights = set()
for name, run in m["runs"].items():
    assert run["selection"] == "val_loss" and not run["pending"]
    assert run["requested"] == m["epochs"] and set(run["scored"]) <= set(m["epochs"])
    for k, v in run["best"].items():
        assert v["direction"] == m["policy"]["promote"][k]
        assert v["step"] == v["epoch"] * 665 and v["epoch"] <= run["latest_epoch"]
        assert len(bytes.fromhex(v["sha256"])) == 32 and v["bytes"] > 100000000
        assert Path(v["file"]).name == v["file"] and v["file"].endswith(".ckpt")
        if k == "val_loss":
            assert v["full"]
        else:
            assert v["epoch"] in run["scored"]
        weights.add(v["sha256"])
print(
    "PASS | 15 scheduled evaluations |",
    len(m["runs"]),
    "runs |",
    len(weights),
    "distinct selected snapshots",
)
