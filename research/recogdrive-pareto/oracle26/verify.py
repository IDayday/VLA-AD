"""Public aggregate arithmetic and coverage checks. No private files needed."""

from pathlib import Path
import json, math

q = json.loads(Path(__file__).with_name("summary.json").read_text())
c = q["checks"]


def same(a, b):
    assert math.isclose(a, b, abs_tol=1.0e-8, rel_tol=0), (a, b)


assert c["supplemental_plans"] + c["existing_plans"] == q["plans"] == 6361295
assert c["supplemental_rows"] == 15319 and c["supplemental_plans"] == 108767
assert (
    c["gt_remaining_mismatch"] == 0
    and c["scalar_metric_max_abs"] < 1e-6
    and c["scalar_state_max_abs"] < 1e-6
)
assert c["scalar_n"] >= 60 and c["replay_error"] < 1e-6 and c["init_delta"] < 1.0e-7
assert c["winner_links"] >= 25 and c["winner_max_abs"] < 1.0e-6
assert c["total"] >= c["samples"] > 0
assert q["high_plans"] == 2885774
v = q["v1"]
u = q["v2"]
assert v["navtrain"]["n"] == 103288 and v["navtrain"]["high_n"] == 100909
assert u["navtrain"]["full"]["links"] == c["gt_links"] == 85216
assert q["segments"] == v["navtrain"]["n"] - c["gt_links"]
same(u["navtrain"]["gt"], c["gt_score"])
for k, a in v.items():
    b = u[k]
    assert a["full"] >= a["gt"] and a["full_matched"] + 1e-9 >= a["high_best"]
    assert b["matched"]["epdms"] + 1e-9 >= b["high"]["epdms"]
    assert b["matched"]["links"] == b["high"]["links"]
    same(b["high"]["gt_same"], b["matched"]["gt_same"])
    same(b["pdms_first"]["pdms"], a["full"])
    same(b["pdms_first"]["v1_first_tie_epdms"], b["full"]["v1_first_tie_epdms"])
    for key in ["full", "matched", "high", "pdms_first", "balanced"]:
        r = b[key]
        assert 0 <= r["epdms"] <= r["relaxed"] + 1e-9 <= 100 + 2e-8 and 0 <= r["ec"] <= 100
        assert 0 <= r["v2_perfect"] <= r["n"] and r["links"] < r["n"]
        if key in ["full", "pdms_first", "balanced"]:
            assert r["n"] == a["n"] and r["links"] == b["full"]["links"]
            same(r["gt_same"], b["gt"])
            assert b["full"]["epdms"] + 1e-9 >= r["epdms"] and a["full"] + 1e-9 >= r["pdms"]
            assert b["balanced"]["pdms"] + b["balanced"]["epdms"] + 1e-9 >= r["pdms"] + r["epdms"]
        else:
            assert r["n"] == a["high_n"]
            assert r["pdms"] <= a["high_best" if key == "high" else "full_matched"] + 1.0e-8
        if key != "balanced":
            assert r["epdms"] + 1e-9 >= r["v1_first_tie_epdms"]


def check(x, counts, means):
    for key in counts:
        assert x["navtrain"][key] == x["train"][key] + x["val"][key]
    for f, weight in means.items():
        same(
            x["navtrain"][f], sum(x[k][f] * x[k][weight] for k in ["train", "val"]) / x["navtrain"][weight]
        )


check(
    v,
    ["n", "high_n", "full_perfect"],
    dict(full="n", gt="n", high_best="high_n", full_matched="high_n", expert_matched="high_n"),
)
for mode in ["full", "high", "matched", "pdms_first", "balanced"]:
    check(
        {k: a[mode] for k, a in u.items()},
        ["n", "links", "v2_perfect"],
        dict(epdms="n", pdms="n", gt_same="n", ec="links", relaxed="n", v1_first_tie_epdms="n"),
    )
print("Coverage, aggregate arithmetic and bounds verified")
