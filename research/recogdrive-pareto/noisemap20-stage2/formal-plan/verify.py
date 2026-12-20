"""Check the public scheduling evidence, including held-out order and optimizer budgets."""

import ast
import json
import hashlib
import math
from pathlib import Path

base = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = {
        line[66:]: line[:64]
        for line in (base / "files.sha256").read_text().splitlines()
    }
    actual = {
        str(p.relative_to(base)): digest(p)
        for p in base.rglob("*")
        if p.is_file() and p.name != "files.sha256"
    }
    assert manifest == actual
    for file in base.rglob("*.py"):
        ast.parse(file.read_text())
    proof = json.loads((base / "starting-weights.json").read_bytes())
    assert (
        proof["full"]
        and proof["epoch"] == 100
        and proof["tensors"] == 562
        and proof["step"] == 66500
    )
    args = json.loads((base / "dry.json").read_bytes())
    assert set(args) == {"A", "B", "D0", "FullR"}
    assert 85109 - 8192 + 11 == 1202 * 64 and 8192 * 25 == 200 * 64 * 16
    assert 1202 * 3 + 400 == 4006
    for arm, r in args.items():
        cfg = r["config"]
        assert (
            cfg["data"] == manifest["code/formal_data.py"]
            and cfg["protocol"] == manifest["code/protocol.md"]
        )
        assert cfg["group"] * cfg["global_batch"] == 1024
        assert cfg["epoch"] == (100 if arm == "FullR" else 50)
        if arm == "FullR":
            assert (
                cfg["selector"]["generator"] == proof["frozen"]
                and cfg["start"] == proof["archive"]
                and len(cfg["selector"]["readouts"]) == 3
            )
        else:
            assert not cfg["selector"] and cfg["order"] == args["D0"]["config"]["order"]
        assert set(r["methods"]) == ({"1", "2", "4"} if arm == "FullR" else {"1", "4"})
        for size, m in r["methods"].items():
            assert m["total_scores"] == m["steps"] * 1024
            assert m["fallback"] == 0 and m["steps"] == (16 if arm == "FullR" else 4)
            assert m["windows"] == [k for k in range(2, m["steps"]) if k not in (8, 9)]
            assert len(m["windows"]) == len(m["durations"]) and all(
                x > 0 for x in m["durations"]
            )
            assert math.isclose(
                sum(m["durations"]) / len(m["durations"]), m["avg_seconds"]
            )
            assert m["switches"] == (327 if arm == "FullR" else 0)
            assert m["checks"] == (6 if arm == "FullR" else 0)
            for label, fields in [
                ("prior", m["versus_reference"]),
                ("serial", m.get("versus_serial", {})),
            ]:
                if fields:
                    assert fields["F"] == 0 and fields.get("M", 0) == 0
                    assert max(v for k, v in fields.items() if k != "grad") < 1.0e-5
                    if arm == "A" and label == "prior":
                        # Both serial and parallel DLC show this larger gradient difference versus DSW.
                        assert 8.0e-5 < fields["grad"] < 8.1e-5
                    else:
                        assert fields["grad"] < 1.0e-5
    traces = json.loads((base / "eval-equivalence.json").read_bytes())
    assert len(traces) == 4 and sum(q["calls"] for q in traces) == 6016
    assert {(q["epoch"], q["model"], q["frames"]) for q in traces} == {
        (e, m, n) for e, m in [(50, "D0"), (100, "FullR")] for n in (256, 992)
    }
    for q in traces:
        assert q["calls"] == len(q["keys"]) * q["frames"]
        assert (
            q["changed_requests"]
            == q["changed_f"]
            == q["changed_label"]
            == q["over_limit"]
            == 0
        )
        assert q["changed_threshold"] == [0, 0] and q["plan_max"] < 0.001
        assert (
            q["single_check_max"] < 0.002
            and max(q["max_error"]) < 0.001
            and q["replay_max"] < 1e-6
        )
        assert q["checkpoint"] == args[q["model"]]["config"]["start"]
    print("Short checks passed. No formal performance estimate.")


if __name__ == "__main__":
    main()
