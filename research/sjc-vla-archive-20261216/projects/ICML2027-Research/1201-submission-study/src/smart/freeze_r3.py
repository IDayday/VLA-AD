"""Lock the r3 numerical repair without changing the r2 scientific design or opening outcomes."""

import json
from pathlib import Path

from official import ROOT, sha256


R2 = ROOT / "env/smart-inputs/formal-density12-protocol-r2.json"
R3 = ROOT / "env/smart-inputs/formal-density12-protocol-r3.json"
REPLACED = ("formal.py", "formal_pool.py", "token_bounds.py")


def freeze():
    protocol = json.loads(R2.read_bytes())
    unchanged = protocol["source_sha256"]
    for source, digest in unchanged.items():
        if sha256(ROOT / source) != digest:
            raise ValueError(f"Frozen r2 source has changed: {source}")
    if sha256(ROOT / protocol["dataset"]) != protocol["dataset_sha256"]:
        raise ValueError("Frozen input manifest changed")
    sources = dict(unchanged)
    for name in REPLACED:
        path = Path("src/smart") / name
        new = path.with_stem(path.stem + "_r3")
        del sources[str(path)]
        sources[str(new)] = sha256(ROOT / new)
    smoke = "src/smart/rank_smoke_r3.py"
    sources[smoke] = sha256(ROOT / smoke)
    new_protocol = {**protocol, "source_sha256": sources, "certificate_revision": "r3",
                    "predecessor_protocol_sha256": sha256(R2),
                    "numerical_repair": "Use materialized per-item rotations matching native SMART bmm layout; reject nonfinite decode."}
    payload = json.dumps(new_protocol, indent=2, sort_keys=True) + "\n"
    if R3.exists() and R3.read_text() != payload:
        raise ValueError("Cannot replace a frozen r3 protocol")
    if not R3.exists():
        R3.write_text(payload)
    print(f"{R3} {sha256(R3)}", flush=True)


if __name__ == "__main__":
    freeze()
