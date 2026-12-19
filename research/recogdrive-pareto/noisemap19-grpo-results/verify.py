"""Offline checks on the anonymous release. Standard library only."""
import ast, csv, hashlib, math, json
from pathlib import Path

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("run without -O")


def read(p):
    return (root / p).read_text(encoding="utf8")


def get(n):
    return json.loads(read(n + ".json"))


def rows(n):
    return list(csv.DictReader(read(n + ".csv").splitlines()))


def sel(n, **where):
    a = [r for r in rows(n) if all(r[k] == str(v) for k, v in where.items())]
    assert len(a) == 1, (n, where, len(a))
    return a[0]


def near(x, y, atol=1e-9):
    assert abs(float(x) - float(y)) <= atol, (x, y)


files = {}
for line in read("files.sha256").splitlines():
    d, path = line.split("  ", 1)
    assert path not in files and ".." not in path and not path.startswith("/")
    assert hashlib.sha256((root / path).read_bytes()).hexdigest() == d, path
    files[path] = d
for path in root.rglob("*.py"):
    ast.parse(path.read_text())
for p in root.glob("*.csv"):
    for row in rows(p.stem):
        assert None not in row and all(
            v is not None and v.lower() not in {"inf", "-inf", "nan"}
            for v in row.values()
        )
for path in root.glob("*.json"):
    json.loads(path.read_text(), parse_constant=lambda x: 1 / 0)
m = get("manifest")
f = get("fingerprint")
r = get("replay")
assert (
    m["G"] == 16
    and m["B"] == 2
    and m["head"] == f["head"]
    and f["locked"]["selected"] == "all"
)
assert sum(math.prod(d) for d in m["trainable"].values()) == 34329219
for tag in "ds":
    assert all(err <= r[tag]["tolerance"][k] for k, err in r[tag]["max_error"].items())
    assert int(sel("dependency", chain=tag, name="plan", where="other")["changed"]) == 0
    assert int(sel("dependency", chain=tag, name="adv", where="other")["changed"]) == 16
for a in r["complete"]:
    assert a["full_repeat_max"] == 0
assert len(rows("transition")) == 360 and len(rows("finite")) == 15
assert len(rows("step_gradient")) == 66
for a in rows("step_gradient"):
    if a["loss"].startswith("res_"):
        assert float(a["norm"]) < 2e-6
for a in rows("events"):
    assert (
        sum(int(a[k]) for k in ["S", "L", "other", "fail"])
        == int(a["n"])
        == 64 * int(a["frames"])
    )
for a in rows("group_opportunity"):
    assert (
        int(a["both_nonzero"]) <= int(a["dual"]) <= int(a["n"]) == 4 * int(a["frames"])
    )
    near(a["observed"], int(a["dual"]) / int(a["n"]))
assert (
    int(
        sel("group_opportunity", model="C2", fold="all", stream="new", kind="witness")[
            "dual"
        ]
    )
    == 4
)
assert max(float(a["max_score_error"]) for a in rows("reward_audit")) < 1e-6
assert len(rows("prior_bounds")) == 36
assert sum(int(a["units"]) for a in rows("costs")) == 896
for a in rows("coupling"):
    near(a["at_equal_cost"], float(a["ratio"]) * float(a["twin_over_two_iid"]))
    near(a["more_var"], 0.5 * (float(a["between"]) + float(a["conditional_noise"])))
    near(
        a["pair_var"],
        float(a["between"])
        + 0.5 * float(a["conditional_noise"]) * float(a["twin_over_two_iid"]),
    )
z = sel("direct_variance", block="joint", fold="check", transform="all")
assert json.loads(z["ci_best"])[1] > 1
for a in rows("tilt"):
    if float(a["alpha"]) == 0:
        near(a["mean"], 0)
assert len(rows("step_eval")) == 495
for a in rows("step_pairs"):

    def arm(k):
        return float(sel("step_eval", seed="all", draw=a["draw"], arm=a[k])["pdms"])

    near(a["mean"], arm("arm") - arm("base"))
assert float(sel("step_pairs", arm="pair", base="noop", draw="first")["mean"]) < 0
for a in rows("compression"):
    b = sel("lane_union", bank=a["bank"], layer=a["layer"])
    assert int(a["keep_switch"]) + int(a["lost_pair"]) == int(b["keep_switch"])
    assert int(a["branches"]) + int(a["lost_branch"]) == int(b["branches"])
    if a["rule"] != "all":
        assert int(a["slots"]) <= 8 * int(a["frames"])
    if a["layer"] in ("verified_change", "strict"):
        assert int(a["switch"]) == 0
assert (
    int(sel("compression", bank="union", layer="mixed", rule="branch")["keep_switch"])
    == 136
)
for a in rows("traffic"):
    assert int(a["robust_choice"]) <= int(a["original_choice"]) <= int(a["n"])
    assert int(a["robust_paced"]) <= int(a["robust_choice"])
assert len(rows("range_factorial")) == 20 and len(rows("fresh_execution")) == 42
for a in rows("range_factorial"):
    near(a["mean"], int(a["hits"]) / int(a["n"]))
print(
    f"PASS {len(files)} hashes, native replay, 896 local batches, 495 update summaries, lane and interval checks"
)
