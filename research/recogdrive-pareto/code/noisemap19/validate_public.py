"""Recompute the main results using Python's standard library and anonymous counts."""

import csv, json, hashlib
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / (name + ".json")).read_bytes())


def totals(name, arm, bank=None):
    with (root / (name + "_sums.csv")).open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r.get("actor", r.get("arm")) == arm
            and (bank is None or r["bank"] == bank)
        ]
    return {
        k: sum(float(r[k]) for r in rows)
        for k in rows[0]
        if k not in ("actor", "arm", "bank", "session")
    }


def close(x, y):
    assert abs(x - y) < 2.0e-6, (x, y)


def verify():
    for line in (root / "files.sha256").read_text().splitlines():
        key, name = line.split("  ", 1)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == key, name
    for arm in "AB":
        r = totals("random", arm)
        assert r["n"] == 2048
        for k in r.keys() - {"n"}:
            close(r[k] / r["n"], read("e1")["random"][arm][k])
        for lib in ("all", "nav", "sta"):
            v = totals("target", arm, None if lib == "all" else lib)
            expected = read("threshold")[arm]["0.5"][lib]
            for k, key in (
                ("n", "targets"),
                ("pre", "pre"),
                ("inv", "inv"),
                ("saved", "saved"),
                ("native_control", "native_hits"),
                ("native_control_any", "native_any"),
                ("native_baseline", "ordinary_hits"),
                ("native_baseline_any", "ordinary_any"),
            ):
                assert v[k] == expected[key], (k, v[k], expected[key])
            m = read("inversion")[arm][lib]
            close(v["pre_mode"] / v["known"], m["semantic_pre"])
            close(v["inv_mode"] / v["known"], m["semantic"])
            if lib == "all":
                for i, t in [(1, "025"), (2, "1")]:
                    x = read("inversion")[arm]["perturb"][i]
                    close(v["random_" + t] / v["inv"], x["random"]["hit"])
                    close(v["grad_" + t] / v["inv"], x["gradient"]["hit"])
                print(
                    arm,
                    "targets / direct / inverse / recovered / transferred",
                    *(
                        int(v[k])
                        for k in ("n", "pre", "inv", "saved", "native_control_any")
                    ),
                )
    for phase in ("ctrl1", "ctrl2"):
        for arm in ("base", "A", "B"):
            v = totals(phase, arm)
            assert v["n"] == 1761 and v["known"] == 1635
            for k in ("ade", "score", "passes", "margin", "hit", "semantic"):
                close(
                    v[k] / v["known" if k == "semantic" else "n"],
                    read(phase)[arm]["all"][k],
                )
    a = read("checks")
    assert a["total"] == sum(r["plans"] for r in a["runs"].values()) == 2048784
    assert all(
        max(r["maxdiff"]) < 1.0e-6 and r["lanes"] == 0 for r in a["runs"].values()
    )
    print("PASS", a["total"], "replay records")


if __name__ == "__main__":
    verify()
