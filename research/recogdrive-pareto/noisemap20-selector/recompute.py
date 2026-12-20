"""Reconstruct descriptive contrasts from the archived summary statistics only."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "noisemap20-value-results" / "data"
METRICS = ("S", "F", "R", "W", "WS", "W90")


def read(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def check(condition, context):
    if not condition:
        raise ValueError(context)


def close(a, b):
    check(abs(a - b) < 1e-6, (a, b))


def value(cell):
    x = {k: cell[k][0] for k in METRICS}
    s, f, r = x["S"], x["F"], x["R"]
    # 100 - E[S] = E[(1-F)(100-S)] + E[F(100-S)], where F is binary per trial.
    x.update(fail_loss=100-f-s+r, pass_loss=f-r)
    check(min(x["fail_loss"], x["pass_loss"], s-r, r-x["WS"]) >= -1e-6, x)
    return x


def gap(a, b):
    d = b["S"] - a["S"]
    saved = a["fail_loss"] - b["fail_loss"]
    progress = a["pass_loss"] - b["pass_loss"]
    close(saved + progress, d)
    return dict(dS=d, dR=b["R"]-a["R"], dF=b["F"]-a["F"], fail_saved=saved,
                pass_saved=progress, fail_share_pct=100*saved/d if d else None)


def calibration(bins, n, total, margin):
    # code/lock.py bins switched frames only. Observations average three paired keys.
    summary = dict(rows=total, switched=n, min_gain=margin)
    for name, rows in bins.items():
        check(sum(count for _, count, _, _ in rows) == n, name)
        pred, obs, error = [100 * sum(count * fn(p, y) for _, count, p, y in rows) / n
                            for fn in (lambda p, y: p, lambda p, y: y, lambda p, y: abs(p-y))]
        summary[name] = dict(predicted=pred, observed=obs, weighted_bin_abs_gap=error)
    # Per example 0 <= fail_cost <= lose_F. The independent heads need not obey this.
    excess = {k: summary["fail_cost"][k] - summary["lose_F"][k]
              for k in ("predicted", "observed")}
    check(excess["observed"] <= 1e-6, "failure cost exceeds event indicator")
    summary["cost_minus_failure_probability"] = excess
    return summary


def derive():
    direct, robust = read("single"), read("robust")
    lock, oof, fit = read("lock"), read("oof"), read("fitting")["matched"]
    check(robust["keys"] == list(range(715232, 715248)), "independent evaluation keys")
    check(fit["epoch"] == 200 and fit["frozen"] == lock["generator"] and
          fit["archive"] == direct["inference"]["D0"]["weights"], "D0 model")
    choice = lock["grid"]["V3"]["chosen"]
    check(choice["config"] == [.01, 0, 1, 1, 1], "V3 grid selection")
    close(direct["switch_agreement"]["ungated"][0], 100)
    close(lock["holdout"]["V3"] * lock["split"][1], choice["count"])
    heads = ("D0", "FullR", "H2", "V2", "V3")
    levels = {h: value(robust["levels"][h]) for h in heads}
    for src in (direct, robust):
        for h in heads[1:]:
            for k in METRICS:
                close(src["levels"][h][k][0] - src["levels"]["D0"][k][0],
                      src["comparisons"][h+"-D0"]["delta"][k][0])
    pools, teachers = {}, {}
    for model in ("D0", "neg", "High"):
        data = read(model+"-discovery")
        check((data["model"], data["frames"], data["logs"], data["sha"]) ==
              (model, 256, 13, direct["inference"][model]["weights"]), model)
        p = data["panels"]["D0"]
        if model == "D0":
            for k in METRICS:
                close(p["reference"][k][0], levels["D0"][k])
        pools[model] = {}
        for policy in ("repeat", "iid", "top3", "equal"):
            a, b, c = [p[str(n)][policy]["pool"][0] for n in (8, 16, 32)]
            pools[model][policy] = dict(k8=a, k16=b, k32=c, add8=b-a, add16=c-b)
        teachers[model] = {"reference": value(p["reference"])}
        for policy in ("top3", "equal", "guided", "pure"):
            cell = p["16"][policy]
            for k in METRICS:
                close(cell[k][0] - p["reference"][k][0], cell["gain_"+k][0])
            close(cell["discovery"][0] - cell["regret"][0], cell["gain_R"][0])
            teachers[model][policy] = dict(**value(cell), pool_R=cell["pool"][0],
                                           pool_minus_redraw_R=cell["pool"][0]-cell["R"][0])
    d, neg = teachers["D0"], teachers["neg"]
    s_gain = levels["V3"]["S"] - levels["D0"]["S"]
    return dict(
        notes=["Scores and rates x100, configuration and margins in raw units. Same 256 frames, 13 logs, equal log weighting except calibration.",
               "K budgets count selection draws only. True feedback selects a class, then fresh keys score it.",
               "Pool metric is max(F*S), not max(S). Guided and pure proposals use true scores.",
               "Calibration weights switched frames. Holdout and OOF use different margins.",
               "Derived contrasts are descriptive. No independent test or inferred confidence intervals."],
        two_key_S={h: direct["levels"][h]["S"][0] for h in heads},
        held16_heads=levels, static_pool_R=pools, true_feedback_16_D0_prior=teachers,
        held16_gaps=dict(D0_to_V3=gap(levels["D0"], levels["V3"]),
                         V3_to_equal=gap(levels["V3"], d["equal"]),
                         V3_to_top3=gap(levels["V3"], d["top3"]),
                         V3_share_of_equal_gain_S_pct=100*s_gain/(d["equal"]["S"]-levels["D0"]["S"]),
                         equal_D0_minus_neg={k: d["equal"][k]-neg["equal"][k]
                                             for k in ("pool_R", "R", "S", "W", "WS")}),
        risk=dict(config=choice["config"],
                  holdout=calibration(lock["calibration"]["holdout"], choice["count"],
                                      lock["split"][1], choice["config"][0]),
                  oof=calibration(oof["bins"], oof["switch"], oof["rows"], 0)))


def trim(x):
    if isinstance(x, dict):
        return {k: trim(v) for k, v in x.items()}
    return round(x, 6) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    archive = HERE / "evidence.json"
    result = trim(derive())
    if parser.parse_args().check:
        check(result == json.loads(archive.read_bytes()), "evidence differs from archived inputs")
        print("OK: model, routing, held-key decompositions, pool budgets and risk calibration")
    else:
        archive.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
