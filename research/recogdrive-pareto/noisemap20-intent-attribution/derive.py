"""Recalculate aggregate identities only. No private inputs or new rollouts."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "noisemap20-stage1"


def read(path):
    return json.loads((DATA / path).read_text(encoding="utf-8"))


def equal(a, b):
    if not math.isclose(a, b, abs_tol=1e-8):
        raise ValueError((a, b))


def delta(a, b):
    return [a[0] - b[1], a[1] - b[0]]


def study():
    p = read("p1-transfer/50/panel.json")
    big = read("p1-transfer/50/larger.json")
    assert p["frames"] == 992 and p["logs"] == 31
    assert p["epoch"] == big["epoch"] == 50 and p["keys"] == big["keys"] == [829, 839]
    n = p["frames"] * len(p["keys"])
    models = dict(p["summary"]["models"])
    more = big["comparisons"]["D0"]["models"]
    assert models["D0"]["level"] == more["D0"]["level"]
    models.update(more)
    out = {}
    for name in ["IL", "A", "B", "D0", "D0freq", "D0hr", "D10", "D10hr",
                 "VR", "V", "FullR", "FullFP", "High", "HighR", "HighFP"]:
        row = models[name]["level"]
        s, f, r = [100 * row[k][0] for k in ("PDMS", "F", "R")]
        fail, slow = 100 - f - s + r, f - r
        equal(s + fail + slow, 100)
        assert min(fail, slow, r - 7 * f / 12, s - r) >= -1e-7
        q = out[name] = dict(PDMS=s, F=f, R=r, fail_loss=fail, pass_progress_loss=slow,
                             mean_EP_given_F=(12 * r / f - 7) * 20)
        if "hit" not in row:
            continue
        h, fh = [100 * row[k][0] for k in ("hit", "feasible_hit")]
        miss, pass_miss = 100 - h, f - fh
        assert -1e-8 <= pass_miss <= miss + 1e-8
        counts = [v * n / 100 for v in (f, fh, pass_miss)]
        for v in counts:
            equal(v, round(v))
        # Partition S into four cells of (F, hit). For pass cells S >= 7/12.
        # Intersect marginal bounds with the known sums R and S-R.
        lo = max(7 * pass_miss / 12, r - fh)
        hi = min(pass_miss, r - 7 * fh / 12)
        flo = max(0, s - r - (h - fh))
        fhi = min(miss - pass_miss, s - r)
        assert lo <= hi + 1e-8 and flo <= fhi + 1e-8
        q.update(pass_n=round(counts[0]), pass_hit_n=round(counts[1]),
                 pass_miss_n=round(counts[2]), hit=h, pass_hit=fh,
                 miss_R=[lo, hi], hit_R=[r - hi, r - lo],
                 miss_S=[lo + flo, hi + fhi], hit_S=[s - hi - fhi, s - lo - flo])
    gains = {}
    for name in ("D0freq", "D0hr", "VR", "V", "FullR", "FullFP"):
        a, b = out[name], out["D0"]
        change = models[name]
        d = {k: a[k] - b[k] for k in ("PDMS", "R", "F", "pass_hit")}
        equal(d["PDMS"], 100 * change["vs_first"]["PDMS"][0])
        d.update(fail_saved=b["fail_loss"] - a["fail_loss"],
                 progress_saved=b["pass_progress_loss"] - a["pass_progress_loss"])
        equal(d["PDMS"], d["fail_saved"] + d["progress_saved"])
        for k in ("hit_S", "miss_S", "hit_R", "miss_R"):
            d[k] = delta(a[k], b[k])
        if name in big["checks"]:
            check = big["checks"][name]
            assert check["max_error"] == 0 and check["checkpoint"] == p["checkpoint"]["D0"]
            sw = change["switch"][0]
            equal(sw, 1 - check["same"] / 992)
            d.update(changed=992 - check["same"], PDMS_on_changed=d["PDMS"] / sw,
                     gained_F_n=round(change["gained_F"][0] * n),
                     lost_F_n=round(change["lost_F"][0] * n))
            equal(d["gained_F_n"] - d["lost_F_n"], a["pass_n"] - b["pass_n"])
        gains[name] = d
    gap = out["IL"]["PDMS"] - out["D0"]["PDMS"]
    rem = out["IL"]["PDMS"] - out["FullFP"]["PDMS"]
    prog = out["FullFP"]["pass_progress_loss"] - out["IL"]["pass_progress_loss"]
    return dict(panel_n=n, panel=out, changes_from_D0=gains,
                IL_gap=dict(before=gap, after=rem, recovered_pct=100 * (1 - rem / gap),
                            pass_progress_remaining=prog, share_remaining_pct=100 * prog / rem))


def finite():
    bank = read("p2-allocation/50/eval-D0-D0.json")
    assert bank["seeds"] == [239, 91, 137] and bank["scenes"] == 256 and bank["logs"] == 13
    a = bank["levels"]["top1"]
    c = bank["upper"]["chosen_by_other_key"]
    x, y, z, t = [100 * k["mean"] for k in
                  (a["R"], c["self_selected"], a["feasible_best_zero_empty"], a["full_best"])]
    equal(x, 100 * c["top1"]["mean"])
    assert x <= min(y, z) and max(y, z) <= t
    route, draw = ((y - x) + (t - z)) / 2, ((z - x) + (t - y)) / 2
    equal(route + draw, t - x)
    s, cross, f = [100 * k["mean"] for k in (a["mean_PDMS"], c["other_key"], c["other_F"])]
    return dict(R00=x, R10=y, R01=z, R11=t, route_first=y - x, route_last=t - z,
                draw_first=z - x, draw_last=t - y, interaction=t - y - z + x,
                route_symmetric=route, draw_symmetric=draw, room=t - x,
                route_pct=100 * route / (t - x), draw_pct=100 * draw / (t - x),
                cross_key_R=cross, cross_key_R_gain=cross - x, native_PDMS=s,
                cross_key_PDMS_gain_bounds=[cross - s, cross + 100 - f - s],
                native_request_best16_PDMS_gain_lower=z - s)


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 6) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(dict(**study(), pool=finite()))
    if args.check:
        if result != json.loads((HERE / "derived.json").read_text(encoding="utf-8")):
            raise SystemExit("recomputation differs")
        print("verified panel, marginal bounds and pool")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
