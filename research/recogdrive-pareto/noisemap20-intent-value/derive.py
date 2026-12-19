"""Reproduce the e20 analysis using only committed aggregate JSON. No private files."""
from pathlib import Path
import json
import math
import sys

P = Path(__file__).resolve().parents[1]


def read(folder, name):
    return json.loads((P / ("noisemap20-" + folder) / (name + ".json")).read_text())


def check(a, b):
    if not math.isclose(a, b, rel_tol=0, abs_tol=1e-8):
        raise ValueError((a, b))


def v(d, k):
    return d[k]["estimate"]


def point(d, k):
    return [round(100*d[k][m], 5) for m in ("estimate", "low", "high")]


def analyze():
    main = read("sft-e20", "natural")
    ctrl = read("sft-controls", "natural-levels")
    pair = read("sft-controls", "natural-paired")
    train = read("high-d0-e20", "exposure")
    high = read("high-d0-e20", "summary")["natural"]
    m = main["20"]["contrasts"]
    b, d, db = [m[k] for k in ["B", "D0", "D0-B"]]
    kpi = ("gate_loss", "progress_loss", "ttc_loss", "comfort_loss")
    for arm in ["B", "D0"]:
        row = m[arm]
        check(v(row, "PDMS"), v(ctrl[arm], "PDMS"))
        check(1-v(row, "PDMS"), sum(v(row, k) for k in kpi))
        check(v(row, "F"), v(row, "F_and_PDMS_atleast80")+v(row, "F_and_PDMS_below80"))
    check(v(d, "PDMS"), v(high["full"], "PDMS"))
    check(-v(db,"PDMS"), sum(v(db,k) for k in kpi))
    check(v(pair["interaction"],"PDMS"), v(db,"PDMS")-v(pair["C-A"],"PDMS"))
    # Reconstruct integers from full-precision frequencies. Repeated exposures count.
    counts = []
    for z in range(8):
        a = train["original"]["by_class"][str(z)]
        def count(rate):
            value = a["slots"] * rate
            check(value, round(value))
            return round(value)
        counts.append(dict(z=z, slots=a["slots"], fail=count(1-a["F"]),
                           pass_below80=count(a["F"]-a["good80"]), pass80=count(a["good80"])))
    total = {k:sum(a[k] for a in counts) for k in ["slots","fail","pass_below80","pass80"]}
    check(total["slots"], train["slots"])
    check(total["slots"], total["fail"]+total["pass_below80"]+total["pass80"])
    check(1-total["fail"]/total["slots"], train["original"]["all"]["F"])
    check(total["pass80"]/total["slots"], train["original"]["all"]["good80"])
    # A deployment policy never sees these outcomes. This cross-read uses
    # previously committed routes, not per-frame choice by realized score.
    swaps = {}
    for e in [1,5,20]:
        c = read("high-d0-e20", f"cross-e{e}")["natural"]
        a = c["shared_noise"]
        check(sum(map(sum,c["counts"])), c["frames"])
        check(sum(c["counts"][i][i] for i in range(8)), c["same"])
        check(v(a["model_full_route_full"], "PDMS"),
              v(main[str(e)]["contrasts"]["D0"],"control_routed_PDMS"))
        for k in ("PDMS","F","R","progress","good90","hit"):
            for prefix in ("full","high"):
                check(v(a["model_"+prefix+"_route_high"],k)-v(a["model_"+prefix+"_route_full"],k),
                      v(a["on_"+prefix],k))
            check(v(a["total"],k),v(a["route"],k)+v(a["generator"],k))
        check(v(a["on_full"],"PDMS"),-sum(v(a["on_full"],k) for k in kpi))
        swaps[str(e)] = dict(
            models={k:{metric:point(d0,metric) for metric in ("PDMS","F","R","progress","good90","hit")}
                    for k,d0 in a.items() if k.startswith("model_")},
            swap_only={k:point(a["on_full"],k) for k in ("PDMS","F","R","progress","good90","hit",*kpi)},
            changed=c["frames"]-c["same"], slow_to_other=sum(c["counts"][0][1:]),
            other_to_slow=sum(r[0] for r in c["counts"][1:]),
            both_modules=point(a["total"],"PDMS"), route_two_order=point(a["route"],"PDMS"))
    budget = {}
    for k in [1,2,4,8,16,32,64]:
        p = "0-"+str(k)+"-"
        budget[str(k)] = dict(B=point(b,p+"best"), D0=point(d,p+"best"),
                              delta_best=point(db,p+"best"),
                              delta_hit90=[-point(db,p+"no90")[i] for i in (0,2,1)],
                              delta_candidate90=point(db,p+"candidates90"),
                              delta_classes90=[round(db[p+"classes90"][i],6) for i in ("estimate","low","high")])
    return dict(source="115d089, seed 19, natural diagnostic, log-equal. Scores and rates x100. "
                       "Intervals from paired source reports. Counts and class counts unscaled.",
                exposure=total, by_class=counts,
                fail_cruise_acc_share_pct=round(100*sum(r["fail"] for r in counts[1:3])/total["fail"],4),
                slow_pass_below80_share_pct=round(100*counts[0]["pass_below80"]/total["pass_below80"],4),
                training_contrasts={k:point(pair[k],"PDMS") for k in ("B-A","C-A","D0-B","interaction","D10-D0")},
                solo_D0_minus_B={k:point(db,k) for k in ("PDMS","F","F_and_PDMS_atleast80","F_and_PDMS_below80","solo_slow","DAC",*kpi)},
                control_D0_minus_B=point(db,"control_routed_PDMS"),
                control_B=point(b,"control_routed_PDMS"),
                control_D0_top1_minus_uniform=point(d,"control_route_gain_PDMS"),
                swaps=swaps, routed_pool=budget)


if __name__ == "__main__":
    data = analyze()
    if sys.argv[1:] == ["--check"]:
        if data != json.loads(Path(__file__).with_name("derived.json").read_text()):
            raise ValueError("Published report differs")
        print("PASS: exposure counts, score identities, route swaps and budget results")
    elif len(sys.argv) == 1:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        raise SystemExit("Run with no arguments to print or --check to compare")
