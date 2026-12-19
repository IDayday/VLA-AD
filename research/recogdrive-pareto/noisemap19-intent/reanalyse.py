"""Descriptive secondary analyses for 82eba6d. CPU, standard library only."""
from pathlib import Path
import csv
import json
import math
from statistics import mean, median, NormalDist

ROOT = Path(__file__).resolve().parent.parent / "noisemap19-icml-results"


def table(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def coverage():
    data = {r["bank"]: {k: int(r[k]) for k in ("n", "two_F", "two_known", "yes")}
            for r in table("P1/value.csv")
            if r["domain"] == "navsim_natural" and r["label"] == "corridor"}
    nav, sta, union = [data[k]["yes"] for k in ("nav", "sta", "union")]
    # Both single-bank positives are subsets of union positives, with unknown overlap.
    return dict(banks=data, union_beyond_sta=union-sta,
                cross_bank_only_range=[max(0, union-nav-sta), union-max(nav, sta)])


def stratify():
    data = {(r["arm"], r["name"]): r for r in table("P2/strata.csv")}
    fields = ["single", "once", "stable"]
    out = {}
    for name in ("no_prior_hit", "rare", "frequent", "all"):
        a, b = [data[arm, name] for arm in ("D0", "NS")]
        assert a["n"] == b["n"]
        delta = [int(b[k])-int(a[k]) for k in fields]
        out[name] = dict(n=int(a["n"]), D0=[int(a[k]) for k in fields],
                         NS=[int(b[k]) for k in fields], NS_minus_D0=delta)
    for k in ("D0", "NS", "NS_minus_D0"):
        for j, v in enumerate(out["all"][k]):
            assert v == sum(out[g][k][j] for g in ("no_prior_hit", "rare", "frequent"))
    return out


def logs_and_arms():
    c = read("P2/comparison.json")
    rows = c["by_log"]
    n = sum(r["n"] for r in rows)
    assert n == 512 and len(rows) == 41
    # by_log contains seed-specific SUMS, not per-log averages.
    to_points = lambda x: round(100*x, 9)
    diffs = [mean(r["cross"]) for r in rows]
    gaps = [mean(r["cross"])-mean(r["short"]) for r in rows]
    assert abs(sum(diffs)/n-c["contrasts"]["cross"]["adv"][0]) < 1e-10
    assert abs(sum(gaps)/n-c["contrasts"]["short"]["primary_minus"][0]) < 1e-10
    bad = [i for i,v in enumerate(diffs) if v < 0]
    same = [k for k in rows[0] if k != "n" and
            all((mean(r[k]) > 0, mean(r[k]) < 0) == (v > 0, v < 0)
                for r,v in zip(rows,diffs))]
    select = {}
    for row in table("P2/diagnostics.csv"):
        name = row["method"]
        if name.startswith(("cross_@_", "plain_@_")) and name.endswith("_0.05") and (
                name.split("_")[3] in ("static","prefix","variance")):
            select[name] = to_points(json.loads(row["delta"])[0])
    assert len(select) == 36
    ordered = sorted(select.items(), key=lambda x: x[1])
    return dict(n=n, logs=len(rows), counts_pos_zero_neg=[sum(x > 0 for x in diffs),
                diffs.count(0), len(bad)], negative_groups_zero_based=bad,
                negative_group_frames=sum(rows[i]["n"] for i in bad),
                positive_contribution=to_points(sum(max(x,0) for x in diffs)/n),
                negative_contribution=to_points(sum(min(x,0) for x in diffs)/n),
                median_log=to_points(median(x/r["n"] for x,r in zip(diffs,rows))),
                cross_vs_NS=to_points(sum(diffs)/n),
                cross_vs_short=to_points(sum(gaps)/n),
                largest_group_fraction_of_net=round(max(gaps)/sum(gaps),6),
                same_sign_vector=same, arms=len(ordered), best=list(ordered[-1]), worst=list(ordered[0]),
                span=round(ordered[-1][1]-ordered[0][1],9),
                arms_within_001=sum(abs(x)<=0.01 for x in select.values()))


def gaussian_upper(p, rho):
    if not 0 <= p <= 1 or rho < 0:
        raise ValueError("invalid base probability or energy")
    if p == 0 or p == 1:
        return p
    f = NormalDist()
    return f.cdf(f.inv_cdf(p)+math.sqrt(2*rho))


def illustrative_budget(strata, rho=.05, alpha=.05):
    # Fixed cohort only. Independence across frame x redraw, not across 4 slots.
    missing = strata["no_prior_hit"]
    assert missing["NS"][0] == 0
    n = 16*missing["n"]
    upper_p = min(1, -4*math.log(alpha)/n)
    f = NormalDist()
    return dict(pathwise_energy_half=rho, fixed_cohort_only=True, trials=n,
                illustrative_p_upper=round(upper_p,10),
                illustrative_q_upper=round(gaussian_upper(upper_p,rho),10),
                min_base_for_10pct=round(f.cdf(f.inv_cdf(.1)-math.sqrt(2*rho)),9),
                examples={str(p):round(gaussian_upper(p,rho),9) for p in [.001,.01,.05,.1]})


def execution():
    grid = read("P3/grid_test.json")
    row = next(r for r in table("P3/grid.csv") if
               (r["split"],r["stream"],r["label"],r["gain"]) == ("test","common","requested","0.75"))
    kinds = json.loads(row["known_grid"])
    assert int(row["n"]) == sum(kinds.values())
    diff = grid["field_vs_old_075"]
    return dict(counts=kinds, n=int(row["n"]),
                fraction_no_raw=round(kinds["no_raw"]/int(row["n"]),7),
                proxy_disagreement=round((diff[1]+diff[2])/sum(diff),7),
                conflict=read("P3/refine_test.json")["conflict"])


def compute():
    strata = stratify()
    return dict(source="82eba6d34f13f8acc4f9e49ed56cbab98ab1f522",
                corridor=coverage(), strata=strata, policy_PDMS_points=logs_and_arms(),
                conditional_examples=illustrative_budget(strata), execution=execution())


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, ensure_ascii=False))
