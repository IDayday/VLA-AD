"""Recompute the descriptive contrasts from committed aggregates. No private input."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent


def read(rel):
    return json.loads((ROOT / rel).read_bytes())


def main():
    doc = read("noisemap27-intent-results/data/delivery.json")
    lev = doc["splits"]["new"]["levels"]
    paired = doc["splits"]["new"]["deltas"]["Dense4096/off minus native/off"]
    entries = {}
    for label in ("native/off", "Dense4096/off", "native/neg"):
        x = {k: v[0] for k, v in lev[label].items()}
        request = [doc["distribution"][label]["request"][str(k)][0] for k in range(8)]
        entries[label] = dict(
            request_pct=request, PDMS=x["S"], progress=x["P"], F=x["F"], W=x["W"],
            pass_wrong=x["F"] - x["W"], W90=x["W90"],
            W_below90=x["W"] - x["W90"], failures=100 - x["F"],
            match_given_pass=100*x["W"]/x["F"], high_given_W=100*x["W90"]/x["W"],
            mean_S_given_W=100*x["WS"]/x["W"],
            S_from_W=x["WS"], S_from_pass_wrong=x["R"]-x["WS"], S_from_fail=x["S"]-x["R"])
    a, b = (entries[k]["request_pct"] for k in ("native/off", "Dense4096/off"))
    tv = sum(abs(i-j) for i,j in zip(a,b))/2
    changed = paired["changed"][0]
    diff = dict(changed_pct=changed, request_marginal_TV_pct=tv,
                changed_minus_TV_pp=changed-tv,
                delta_PDMS=paired["S"], delta_progress=paired["P"],
                delta_W=paired["W"],delta_W90=paired["W90"])
    folds = {}
    for name, fold in zip(("train","val"), read("noisemap19-sft-results/exposure.json")["folds"]):
        m = fold["map_execution"]  # rows are bank main labels, columns tracked geometry
        n = sum(map(sum,m))
        diag = sum(m[j][j] for j in range(8))
        assert n == fold["plans"] and [sum(col) for col in zip(*m)] == fold["class_counts"]
        n46 = sum(fold["class_counts"][j] for j in (4,6))
        same = sum(m[j][j] for j in (4,6))
        folds[name] = dict(frames=fold["frames"], multi=fold["multi"],
                           multi_pct=100*fold["multi"]/fold["frames"],
                           all_plans=n, diagonal=diag, diagonal_pct=100*diag/n,
                           motion_change_plans=n46, same_direction_main=same,
                           same_direction_main_pct=100*same/n46)
    oracle = read("oracle26/summary.json")["v2"]
    ties = {name: row["pdms_first"]["epdms"]-row["pdms_first"]["v1_first_tie_epdms"]
            for name,row in oracle.items()}
    env = read("noisemap20-stage2/full-100/environment.json")
    matched = {k: env[k]["2"]["all"] for k in ("D0-19-100","B-19-100")}
    print(json.dumps(dict(
        scope="Ratios of equal-log means in percent, not classification accuracy against a best decision. "
              "Request is fixed across keys. TV is the minimum change share over couplings. "
              "Bank label conventions differ, so disagreement is not a label error rate. "
              "The V2 gap includes unary scores and temporal compatibility, using future data.",
        six_keys=entries, V_vs_native=diff, bank=folds, matched_100_not_200=matched,
        V2_gap_at_same_V1_max=ties),ensure_ascii=False,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
