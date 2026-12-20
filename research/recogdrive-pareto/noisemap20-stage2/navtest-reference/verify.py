"""Regenerate paired S0 comparisons from anonymous cluster sums. Python standard library."""

import ast
import hashlib
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def interval(x):
    x = sorted(x)

    def q(p):
        k = (len(x) - 1) * p
        i = int(k)
        return x[i] + (k - i) * (x[i + 1] - x[i])

    return [q(0.025), q(0.975)]


def compute(data):
    sizes = data["scenes_per_session"]
    assert len(sizes) == 44 and sum(sizes) == data["frames"] == 12146
    assert min(sizes) > 0 and data["logs"] == 136 and not any(data["overlap"].values())
    ctrl = data["reference"]
    assert (
        ctrl["actor_not_IL"] == 326
        and ctrl["old_not_IL"] == 0
        and ctrl["extracted"] == 347
    )
    assert ctrl["RL"]["keys"] == 694 and ctrl["IL"]["keys"] == 347
    assert (
        data["recheck"]["rows"] == data["recheck"]["same"] == 768
        and data["recheck"]["max_error"] == 0
    )
    assert data["recheck"]["source"] == data["recheck"]["candidate"]
    out = {"means": {}, "paired": {}}
    rng = random.Random(20261008)
    ids = range(44)
    draws = [[rng.randrange(44) for _ in ids] for _ in range(10000)]
    ns = [sum(sizes[i] for i in ix) for ix in draws]
    policies = data["policies"]
    for a, r in policies.items():
        assert len(set(r["shards"])) == 16
        stats = out["means"][a] = {}
        for k, x in r["sums"].items():
            assert len(x) == 44 and all(0 <= v <= n + 1e-7 for v, n in zip(x, sizes))
            stats[k] = 100 * sum(x) / sum(sizes)
        assert stats["R"] <= min(stats["F"], stats["PDMS"]) + 1e-6
        assert stats["F90"] <= stats["F"]
    assert abs(out["means"]["IL"]["PDMS"] - 85.97122092943245) < 1e-7
    pairs = [("RL", "IL")]
    for a in policies:
        if a in ("IL", "RL"):
            continue
        for b in ("RL", "IL", "A", "B", "D0"):
            if b in policies and a != b:
                pairs.append((a, b))
    for a, b in pairs:
        stats = out["paired"][a + "_vs_" + b] = {}
        for k, v in policies[a]["sums"].items():
            x = [i - j for i, j in zip(v, policies[b]["sums"][k])]
            d = 100 * sum(x) / sum(sizes)
            assert abs(out["means"][a][k] - out["means"][b][k] - d) < 1e-7
            stats[k] = [
                d,
                *interval(100 * sum(x[i] for i in ix) / n for ix, n in zip(draws, ns)),
            ]
    return out


if __name__ == "__main__":
    data = json.loads((HERE / "sessions.json").read_bytes())
    assert data["protocol"] == digest(HERE / "code/protocol.md")
    result = compute(data)
    if sys.argv[1:] == ["--write"]:
        (HERE / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    else:
        assert not sys.argv[1:]
        allfiles = {
            str(p.relative_to(HERE)): digest(p)
            for p in HERE.rglob("*")
            if p.is_file() and p.name != "files.sha256"
        }
        assert allfiles == {
            s[66:]: s[:64] for s in (HERE / "files.sha256").read_text().splitlines()
        }
        for f in allfiles:
            if f.endswith(".py"):
                ast.parse((HERE / f).read_text())
        target = json.loads((HERE / "results.json").read_bytes())
        for block, table in result.items():
            for item, stats in table.items():
                for k, v in stats.items():
                    saved = target[block][item][k]
                    if isinstance(v, list):
                        assert len(saved) == len(v) == 3 and all(
                            math.isclose(x, y, abs_tol=1.0e-8) for x, y in zip(saved, v)
                        )
                    else:
                        assert math.isclose(v, saved, abs_tol=1.0e-8)
    for k, v in result["means"].items():
        print(k, {m: round(t, 4) for m, t in v.items()})
    print("RL minus IL", result["paired"]["RL_vs_IL"]["PDMS"])
