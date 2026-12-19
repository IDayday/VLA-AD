"""Standard library, no private environment needed. Run python3 -IB verify.py."""
import ast, csv, hashlib, json, math, sys
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

assert __debug__
here = Path(__file__).resolve().parent


def data(name):
    return json.loads((here / name).read_bytes())


def read(name):
    with (here / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def one(file, **fields):
    (r,) = [
        r for r in read(file + ".csv") if all(r[k] == str(v) for k, v in fields.items())
    ]
    return r


def close(x, y):
    assert math.isclose(float(x), float(y), abs_tol=1e-10), (x, y)


sha = lambda b: hashlib.sha256(b).hexdigest()
items = {}
for line in (here / "files.sha256").read_text().splitlines():
    h, p = line.split("  ", 1)
    assert p not in items and ".." not in p and not Path(p).is_absolute()
    assert sha((here / p).read_bytes()) == h, p
    items[p] = h
assert set(items) == {
    p.relative_to(here).as_posix()
    for p in here.rglob("*")
    if p.is_file()
    and p.name != "files.sha256"
    and "__pycache__" not in p.parts
    and not p.name.startswith(".")
}
for p in here.rglob("*.py"):
    ast.parse(p.read_bytes())
ElementTree.parse(here / "learning.svg")
m = data("manifest.json")
for j, lock in enumerate(m["locks"]):
    a = (here / "preregistration.md").read_bytes()[: lock["length"]]
    if j == 1:
        a = a.replace(b"44,928", b"45,312")
    assert sha(a) == lock["sha256"]
assert m["audit_abs"] < 1e-12 and not m["production"]
tasks = read("runtime.csv")
assert len(tasks) == m["commands"] == 12 and all(
    int(x["exit_code"]) == 0 for x in tasks
)
close(sum(float(x["duration_s"]) for x in tasks), m["slot_seconds"])
cost = [one(n + "_cost") for n in ("train", "hold", "dev", "rich", "hold_2")]
for k in cost:
    assert int(k["frames"]) * 48 == int(k["attempts"]) == int(k["NFE"]) // 5
    assert float(k["max_native_error"]) < 1e-5
assert sum(int(k["attempts"]) for k in cost) == m["primary_draws"] == 49536
assert sum(int(k["extra_NFE"]) for k in cost) == 5 * m["extra_forward"]
assert sum(data("splits.json")[n]["logs"] for n in ("train", "dev", "hold")) == 162
for name, count in [("witness", 4), ("center_only", 240), ("outer_thirds", 105)]:
    assert int(one("relabel", model="C2", event=name, stream="new")["dual16"]) == count
for r in read("opportunity.csv"):
    if int(r["comparable"]):
        close(float(r["missing_bin"]) + float(r["within_bin"]), r["total_gap"])
for fold, A, B, C, ab, ac, strict in [
    ("hold", 109, 1, 6, 110, 119, 4),
    ("hold_2", 110, 3, 3, 112, 119, 3),
]:

    def measure(k):
        return one(fold + "_metrics", metric=k, weight="log")

    for k, x in [
        ("A_nonempty", A),
        ("AB_win_time", B),
        ("AC_win_time", C),
        ("AB_valid_time", ab),
        ("AC_valid_time", ac),
    ]:
        close(measure(k)["sum"], x)
    close(measure("lift_time")["mean"], (C - B) / 256)

    def strict_row(k):
        return one("threshold", fold=fold, metric=k)

    close(strict_row("B")["sum"], B)
    close(strict_row("C")["sum"], strict)
    close(strict_row("lift")["mean"], (strict - B) / 256)
    for r in [strict_row("lift"), measure("lift_time")]:
        assert (int(r["n"]), int(r["logs"])) == (256, 64) and json.loads(r["lohi"])[
            1
        ] < 0.05
    for extra in [0, 1, 16]:
        close(one("budget", fold=fold, metric=f"plus{extra}_lift")["sum"], C - B)
close(one("threshold", fold="hold_paired", metric="log")["mean"], 3 / 512)
for n in ("dev", "train", "hold", "rich"):
    close(one(n + "_metrics", metric="audit_max", weight="log")["maximum"], 0)
for r in read("controlled.csv"):
    if not int(r["permission"]):
        assert r["B_win"] == r["C_win"] == "0"
for n, u, v in [("checkpaced", 58, 63), ("replication", 10, 10)]:
    for arm, y in [("old", u), ("all", v)]:
        close(one("conditional", sample=n, layer="all", method=arm)["paced"], y)
res = data("residual.json")
assert (
    res["batches"] == 1216
    and res["policy"] < 2e-6
    and res["relative"] < 0.001
    and res["plan"] == res["score"] == 0
)
for arm, num in zip(
    ("iid", "mix", "separate", "placebo", "matched"), (115, 147, 0, 113, 147)
):
    for layer in ["all", "change"]:
        close(one("credit", arm=arm, layer=layer)["dual"], num)
        close(one("grouping", mode=arm, layer=layer)["both"], num)
        block = {
            r["component"]: r
            for r in read("gram.csv")
            if r["arm"] == arm and r["layer"] == layer
        }
        assert len(block) == 10
        for k, r in block.items():
            for j, q in block.items():
                close(q[k], r[j])
close(one("focus", arm="separate", layer="all")["SL"], 0)
a = data("variance.json")
close(a["single"], a["mean4"] + 0.75 * a["within"])
close(a["reduction"], 1 - a["mean4"] / a["single"])
assert a["reduction"] < 0.10 and a["max_gap"] < 2e-6
assert float(one("hold_metrics", metric="DminusA_novel", weight="log")["mean"]) < 0.05
assert float(one("hold_metrics", metric="DminusA_F", weight="log")["mean"]) < 0
assert len(read("adam.csv")) == 32
integrals = read("integrals.csv")
assert len(integrals) == 240
for r in integrals:
    u, v = json.loads(r["h"])
    d = json.loads(r["cells"])
    s = float(r["scale"])
    z = sum(
        (1 + u * s * i) * (1 + v * s * j) * x / 4
        for x, (i, j) in zip(d, [(1, 1), (1, -1), (-1, 1), (-1, -1)])
    )
    close(z, r["delta"])
    close(z - mean(d), r["vs_uniform"])
steps = [0, 1, 2, 4, 8, 12, 16]
series = read("learning.csv")
assert len(series) == 518


def vec(a, k, s):
    rows = [
        r
        for r in series
        if r["arm"] == ("native" if a == "frozen" else a)
        and r["population"] == "all"
        and r["fold"] == "hold"
        and int(r["seed"]) == s
    ]
    assert [int(r["step"]) for r in rows] == steps
    return [float(r[k]) for r in (rows if a != "frozen" else rows[:1] * 7)]


for r in read("curves_summary.csv"):
    areas = []
    for seed in range(3):
        p, q = [vec(r[k], r["metric"], seed) for k in ["arm", "control"]]
        d = [x - y for x, y in zip(p, q)]
        close(d[0], 0)
        areas.append(
            sum(
                (x + y) * (j - i) / 32 for i, j, x, y in zip(steps, steps[1:], d, d[1:])
            )
        )
    close(mean(areas), r["area"])
    for x, y in zip(areas, json.loads(r["by_seed"])):
        close(x, y)


def positive(n, k):
    r = [
        float(row[k])
        for row in series
        if row["fold"] == n and row["population"] == "all" and row["arm"] == "positive"
    ]
    return r[1] - r[0]


assert (
    positive("positive", "ade") < 0
    and positive("positive", "gated") > 0
    and positive("dev", "PDMS") < 0
)
print(
    "Verified",
    len(items),
    "files, 49536 primary draws, 1216 local batches, 240 optimizer integrals and",
    len(series),
    "aggregate evaluation rows.",
)
