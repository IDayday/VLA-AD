"""Lock by inner request S before calling panel or single."""

import hashlib
import json
import os
from pathlib import Path

base = Path(os.environ["OUT"]) / "current"
data = json.loads((base / "inner.json").read_bytes())
assert abs(data["levels"]["Dense4096"]["S"][0] - 89.52110) < 0.00005
arms = ["value", "winner", "regret"]
for arm in arms:
    assert (
        data["weights"][arm]
        == hashlib.sha256((base / arm / "best.pt").read_bytes()).hexdigest()
    )
pick = max(arms, key=lambda name: data["levels"][name]["S"][0])
with (base / "lock.json").open("x") as f:
    json.dump(
        dict(primary=pick, weights=data["weights"], selection="inner S only"),
        f,
        indent=2,
    )
