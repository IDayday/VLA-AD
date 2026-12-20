"""Check exposure counts, model identities and contrasts with Python alone."""

from pathlib import Path
from statistics import mean
from math import isclose, isfinite
from hashlib import sha256
import ast
import json

here = Path(__file__).resolve().parent


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def data(name):
    return json.loads((here / (name + ".json")).read_bytes())


def eq(x, y):
    assert isclose(x, y, abs_tol=1e-7, rel_tol=1e-9), (x, y)


def verify():
    assert {
        str(f.relative_to(here)): sha(f)
        for f in here.rglob("*")
        if f.is_file() and f.name != "files.sha256"
    } == {s[66:]: s[:64] for s in (here / "files.sha256").read_text().splitlines()}
    for f in here.rglob("*.py"):
        ast.parse(f.read_text())
    study = data("study")
    ctx = study["context"]
    assert ctx["identity"] == data("../high-100/verified")["full"]
    assert (
        ctx["identity"]["frozen"] == ctx["checkpoint"]
        and ctx["identity"]["tensors"] == 562
    )
    assert ctx["max_delta"] <= 2e-6 and ctx["groups"] == [81, 20, 13, 31]
    assert ctx["train"] == 1621 and ctx["valid"] == 427
    assert (
        study["extra_generation"] == study["extra_scoring"] == 0
        and study["additional_pre_action"] == 620
    )
    assert study["queries_reused"] == 9830400
    audit = data("../p2-replication/relative/updates")
    assert audit["draws"] == study["queries_reused"]
    runs = {(r["model"], r["seed"]): r for r in study["feedback"]}
    assert len(runs) == 6
    for r in audit["records"]:
        c = r["config"]
        row = runs[c["name"], c["seed"]]
        for field in ("schedule", "generator", "arms"):
            assert row[field] == c[field]
        assert c["ids"] == ctx["inputs"] and c["observations"] == ctx["prior"]
        assert row["frames"] == 2048 and row["feedback"] == [409600] * 4
        assert row["classes"][-1] == 8
    for m in ("D0", "neg"):
        for scope in ("full", "prob"):
            fits = data(f"{scope}-{m}")
            assert (
                len(fits) == 12
                and len({(k["identity"]["arm"], k["identity"]["seed"]) for k in fits})
                == 12
            )
            for r in fits:
                v = r["identity"]
                assert (
                    v["scope"] == scope
                    and v["model"] == m
                    and v["code"] == sha(here / "code/fit_dm.py")
                )
                assert (
                    v["training"] == runs[m, v["seed"]]["combined"]
                    and v["context"] == ctx["context"]
                )
                assert r["fit_slots"] + r["valid_slots"] == 409600
                assert len(r["history"]) == 50 and all(
                    isfinite(x) for line in r["history"] for x in line
                )
                best = min(r["history"], key=lambda a: a[2])
                assert best[0] == r["epoch"] and best[2] == r["mse"]
    for n, source in [(256, "relative/held"), (620, "extension/relative")]:
        a = data(f"panel-{n}")
        h = data("../p2-replication/" + source)
        assert (
            a["logs"] == h["logs"]
            and a["keys"] == h["keys"]
            and a["metrics"] == h["metrics"]
        )
        p = a["D0"]["full"]["balanced"]
        assert a["criterion"] == all(p[k]["R"][1] > 0 for k in ("vs_iid", "vs_start"))
        for scope in ("full", "prob"):
            for i, model in enumerate(("D0", "neg")):
                rows = a[model][scope]
                for j, arm in enumerate(h["arms"]):
                    r = rows[arm]
                    assert len(r["seeds"]) == 3
                    for k, key in enumerate(h["metrics"]):
                        value = r["level"][key][0]
                        eq(value, mean(t[k] for t in r["seeds"]))
                        for m, t in (("start", 0), ("policy", -1)):
                            ref = a[model][m] if t == 0 else a[model][m][arm]
                            eq(ref[key][0], h["mean"][t][i][1][j][k])
                            eq(r["vs_" + m][key][0], value - ref[key][0])
                        eq(r["vs_iid"][key][0], value - rows["iid"]["level"][key][0])
                        if scope == "full":
                            eq(
                                r["vs_prob"][key][0],
                                value - a[model]["prob"][arm]["level"][key][0],
                            )
                        if i == 0:
                            z = a["cross"][scope][arm]
                            eq(
                                z["gap"][key][0],
                                value - a["neg"][scope][arm]["level"][key][0],
                            )
                            eq(
                                z["interaction"][key][0],
                                r["vs_iid"][key][0]
                                - a["neg"][scope][arm]["vs_iid"][key][0],
                            )
    print("checked 48 readouts and both panels")


if __name__ == "__main__":
    verify()
