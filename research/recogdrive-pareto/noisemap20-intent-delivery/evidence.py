"""Summarize the archived measurements. No new model predictions."""
import argparse
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "noisemap20-stage1"
LABELS = ["slow", "cruise", "accelerate", "decelerate", "left_change",
          "left_turn", "right_change", "right_turn"]


def read(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf-8"))


def same(a, b):
    if not isclose(a, b, abs_tol=2e-7):
        raise ValueError((a, b))


def diff(a, b):
    return [a[0] - b[1], a[1] - b[0]]


def pct(items):
    return [100*x for x in items]


def marginals(model):
    m = {k: 100*v[0] for k, v in model["level"].items()}
    f, w = m["F"], m["feasible_hit"]
    u = f - w
    fp = (12*m["R"] - 7*f)/5
    assert -1e-6 <= u <= f and -1e-6 <= fp <= f + 1e-6
    return dict(F=f, W=w, U=u, FP=fp, S=m["PDMS"], R=m["R"],
                WP=[max(0, fp-u), min(w, fp)],
                W90=[max(0, m["pass90"]-u), min(w, m["pass90"])])


def both_bounds(d, g, lost, u0, u1):
    # d is the point or interval for delta E[WP], in points.
    # A new W can only come from a newly passed or a previously mismatched pass.
    return [5/12*(d[0]-g-u0), 5/12*(d[1]+lost+u1)]


def compare(rows, before, after, detail=None):
    a, b = marginals(rows[before]), marginals(rows[after])
    pair = rows[after]["vs_D10"] if before == "D10" else rows[after]
    g, lost = [100*pair[k][0] for k in ("gained_F", "lost_F")]
    same(g - lost, b["F"] - a["F"])
    wp = diff(b["WP"], a["WP"])
    high = diff(b["W90"], a["W90"])
    fp = b["FP"] - a["FP"]
    result = dict(reference=before, delta_S=b["S"]-a["S"],
                  delta_W=b["W"]-a["W"], delta_FP=fp,
                  delta_WP_marginal_bounds=wp, delta_W90_marginal_bounds=high,
                  both_F_S_contribution_bounds=both_bounds([fp, fp], g, lost, 0, 0))
    if detail is not None:
        d = detail[after]["vs_"+before]
        point = {k: pct(d[k]) for k in ("hit_FP", "miss_FP", "hit_F", "hit_R",
                                         "hit90", "switch", "switch_same")}
        same(point["hit_FP"][0] + point["miss_FP"][0], fp)
        same(point["hit_F"][0], result["delta_W"])
        same((7*result["delta_W"]+5*point["hit_FP"][0])/12, point["hit_R"][0])
        for bounds, key in [(wp, "hit_FP"), (high, "hit90")]:
            assert bounds[0]-1e-5 <= point[key][0] <= bounds[1]+1e-5
        wp = [point["hit_FP"][0]]*2
        result["observed_with_log_CI"] = point
        result["share_same_execution_among_switches_pct"] = (
            100*point["switch_same"][0]/point["switch"][0])
        for name, model in ((before, a), (after, b)):
            result[name+"_P_given_W"] = 10000*detail[name]["level"]["hit_FP"][0]/model["W"]
    # Gain on *all newly delivered outputs*, even if the old one missed.
    # D0 = E[F0(1-S0)]. F0 outside W1 has mass at most lost + U1.
    d0 = a["F"]-a["R"]
    new_wp = b["WP"]
    if detail is not None:
        new_wp = [detail[after]["level"]["hit_FP"][0]*100]*2
    new_loss_min = 5/12*(b["W"]-new_wp[1])
    new_loss_max = 5/12*(b["W"]-new_wp[0])
    result["new_W_S_contribution_bounds"] = [
        max(0, d0-5/12*(lost+b["U"])) - new_loss_max,
        d0 + min(g, 100-a["F"]-a["S"]+a["R"]) - new_loss_min]
    bounds = both_bounds(wp, g, lost, a["U"], b["U"])
    result["both_W_S_contribution_bounds"] = bounds
    result["outside_both_W_S_contribution_bounds"] = [result["delta_S"]-v for v in bounds[::-1]]
    return result


def panel(epoch):
    first = read(f"p1-value/{epoch}/one")["natural"]
    second = read(f"p1-transfer/{epoch}/panel")["summary"]
    assert (first["scenes"], first["logs"], first["key_count"]) == (256, 13, 4)
    assert (second["scenes"], second["logs"], second["key_count"]) == (992, 31, 2)
    small = {**first["models"], **read(f"p1-value/{epoch}/natural-additional")["vs_D0"]}
    detail = read(f"p1-value/{epoch}/natural-decomposition")["models"]
    large = {**second["models"],
             **read(f"p1-transfer/{epoch}/larger")["comparisons"]["D0"]["models"]}
    def compute(rows, names, d):
        return {n: compare(rows, "D10" if n == "D10hr" else "D0", n, d) for n in names}
    names = ["FullFP", "FullR", "D0hr", "D10hr", "VR"]
    return dict(natural256=compute(small, names, detail),
                extra992=compute(large, names+["D0freq"], None),
                hr_minus_FullFP_W90_992=diff(marginals(large["D0hr"])["W90"],
                                               marginals(large["FullFP"])["W90"]))


def transitions():
    data = read("high-50/retention")["natural"]
    rows = {}
    for key, row in data.items():
        m = row["matrix"]
        total = sum(map(sum, m))
        assert row["requests"]*2 == total
        lost = sum(m[3][:3])
        gained = sum(v[3] for v in m[:3])
        same(sum(v[3] for v in m) - sum(m[3]), gained-lost)
        rows[key] = dict(request_keys=total, low=sum(m[2]), low_to_high=m[2][3],
                         old_high=sum(m[3]), kept_high=m[3][3], gained=gained, lost=lost,
                         lost_to_fail=m[3][0], lost_to_miss=m[3][1], lost_to_low=m[3][2],
                         net=gained-lost,
                         paired_W80=pct([row["high_minus_full"]["correct_F_80"][k]
                                         for k in ("estimate", "low", "high")]))
    assert all(rows["kept"][k]+rows["lost"][k]==rows["all"][k]
               for k in rows["all"] if k != "paired_W80")
    return rows


def exposure():
    x = read("high-50/exposure")
    counts = {}
    for i, name in enumerate(LABELS):
        m = x["original"]["by_class"][str(i)]
        n = m["slots"]
        counts[name] = dict(slots=n, F_low80=round(n*(m["F"]-m["good80"])),
                            F_high80=round(n*m["good80"]), fail=round(n*(1-m["F"])))
        assert sum(v for k, v in counts[name].items() if k != "slots") == n
    n = x["slots"]
    low = sum(v["F_low80"] for v in counts.values())
    assert sum(v["slots"] for v in counts.values()) == n
    slow = counts["slow"]["F_low80"]
    return dict(slots=n, F_low80=low, slow_share_pct=100*slow/low,
                non_slow_F_low80_pct=100*(low-slow)/n,
                expected_masked_non_slow_low_pct=25*(low-slow)/n,
                changed_frame_or_request_pct=100*(1-x["same_class_shared"]/n),
                classes=counts)


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 6) if isinstance(x, float) else x


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = rounded(dict(epoch20=panel(20), epoch50=panel(50),
                       historical_filter=transitions(), historical_exposure=exposure()))
    if args.check:
        if out != json.loads((HERE / "evidence.json").read_text()):
            raise SystemExit("summary mismatch")
        print("Verified paired identities, bounds, transitions and exposure.")
    else:
        print(json.dumps(out, indent=2, allow_nan=False))
