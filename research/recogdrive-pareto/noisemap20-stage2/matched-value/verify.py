"""Audit matched-execution models, pairing arithmetic and empirical evaluation budgets."""

import json
import ast
import statistics
import hashlib
import math
from pathlib import Path

root = Path(__file__).resolve().parent


def eq(a, b):
    assert math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-7), (a, b)


def run():
    files = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.name != "files.sha256"
    }
    assert files == {
        s[66:]: s[:64] for s in (root / "files.sha256").read_text().splitlines()
    }
    for s in files:
        if s.endswith(".py"):
            ast.parse((root / s).read_text())
    rows = 0
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not folder.name.isnumeric():
            continue
        r = json.loads((folder / "fit.json").read_bytes())
        assert r["observations"] == 1760 and r["split"] == [6546, 1646, 512]
        assert (
            r["training_calls_reused"] == 8192 * 8 * 3
            and r["additional_training_calls"] == 0
        )
        assert r["logs"] == [81, 20] and r["targets"] == ["MP", "M", "F"]
        assert [m["seed"] for m in r["seeds"]] == [19, 37, 71]
        for v in r["seeds"]:
            assert len(v["weights"]) == 64
            assert v["epoch"] in [d["epoch"] for d in v["history"]]
        panels = json.loads((folder / "contrasts.json").read_bytes())
        assert [p["rows"] for p in panels] == [256, 992] and [
            p["logs"] for p in panels
        ] == [13, 31]
        for i, q in enumerate(panels):
            assert (
                q["epoch"] == int(folder.name)
                and q["keys"] == [[701, 709, 719, 727], [829, 839]][i]
            )
            assert q["weight"] == panels[0]["weight"]
            data = q["policies"]
            assert set(data) == {"B", "D0", "FullFP", "MatchFloor", "MatchOnly", "VR"}
            for arm, d in data.items():
                eq(statistics.mean(d["PDMS_by_key"]), d["PDMS"][0])
                assert (
                    d["R"][0] <= d["F"][0] + 1.0e-6
                    and d["F90"][0] <= d["F"][0] + 1.0e-6
                )
                if arm != "B":
                    eq(d["correct_R"][0] + d["wrong_R"][0], d["R"][0])
                    assert (
                        d["MP"][0] <= d["M"][0] + 1.0e-6
                        and d["M"][0] <= d["F"][0] + 1.0e-6
                    )
            for tag, v in q["paired"].items():
                a, b = tag.split("_vs_")
                for k in set(data[a]) & set(data[b]) & set(v):
                    eq(data[a][k][0] - data[b][k][0], v[k][0])
                for c in ("F", "M"):
                    if "gained_" + c in v:
                        eq(v["gained_" + c][0] - v["lost_" + c][0], v[c][0])
            rows += 1
    assert rows >= 2
    print("Verified matched-action readouts and paired changes on", rows, "panels.")


if __name__ == "__main__":
    run()
