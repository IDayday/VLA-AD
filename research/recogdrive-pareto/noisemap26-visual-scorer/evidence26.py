"""Recompute aggregate identities only. No simulator, weights or private records."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = "noisemap23-scorer-results/"
NEW = "noisemap25-decision-results/"
BASE = "Dense4096"


def require(ok, msg="inconsistent evidence"):
    if not ok:
        raise ValueError(msg)


def same(x, y):
    require(math.isclose(x, y, rel_tol=0, abs_tol=2e-5), (x, y))


def compute():
    sources = {}

    def read(path):
        raw = (HERE.parent/path).read_bytes()
        sources[path] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    r = read("noisemap24-intent-results/routing.json")
    p = read(OLD+BASE+"/pool.json")
    cache = read(OLD+BASE+"/cache.json")
    full = read(OLD+"FullParts/pool.json")
    c = read(NEW+"components.json")
    u = read(NEW+"union.json")
    ep = read(NEW+"ep-split.json")
    inn = read(NEW+"inner-full.json")
    inputs = read(NEW+"inputs.json")
    require(r["weights"] == c["weights"] and r["checked_live"] == c["checked_live"] == {"1":True, "16":True})
    require(c["weights"]["pool"] == p["digests"][BASE] == inn["parent"])
    require(cache["locked_weights"][BASE] == [c["weights"][k] for k in ("one", "pool")])
    require(r["keys"] == c["keys"] == u["keys"] == ep["keys"] == [91,137])
    require(r["frames"] == c["frames"] == u["frames"] == 256 and u["logs"] == 13)
    require(u["pool_reference"] == c["locked_sha256"]["pool"] and u["labels_sha256"] == c["labels_sha256"])
    m = {k:v[0] for k,v in c["metrics"].items()}
    route = {k:v[0] for k,v in r["metrics"].items()}
    joint = u["all9_plus_parent"]
    now, best = m["S"], m["oracle_S"]
    for s in (route["S"], p["levels"]["formula_0.0"]["S"][0], joint["parent_S"][0]):
        same(s, now)
    same(best, route["oracle_S"])
    same(best-now, m["regret"])
    # For each fixed request the two-slot mean cannot exceed its maximum.
    # Linearity survives averaging within frame and then equally across logs.
    per_request = [route[f"request{i}_best"] for i in range(8)]
    uniform_bound, fixed_bound = sum(per_request)/8, max(per_request)
    require(uniform_bound <= fixed_bound < now < best)
    bounds = dict(request_pair_oracle=per_request, uniform16_upper=uniform_bound,
                  fixed_request_upper=fixed_bound, gain_vs_uniform_lower=now-uniform_bound,
                  gain_vs_fixed_lower=now-fixed_bound,
                  fraction_of_uniform_to_oracle_gap_lower=(now-uniform_bound)/(best-uniform_bound))
    # The event "winner Q<80" implies all true >=90 solutions have Q<80.
    # Hence the three cells below are disjoint even when several true solutions qualify.
    share, gap = m["avoidable_low"], m["rescue_below60"]
    rare = dict(all_rows_pct=share, loss=gap)
    for suffix, total in (("rate",share),("loss",gap)):
        a,b = [m["rescue_"+k+"80_"+suffix] for k in ("winner_Qlt","all_high_Qlt")]
        require(0 <= a <= b <= total)
        rare[suffix+"_pct_of_severe"] = dict(winner_below80=100*a/total,
            winner_ge80_all_good_below80=100*(b-a)/total, some_good_ge80=100*(total-b)/total)
    rare["winner_ge80_pct_of_severe"] = 100-rare["rate_pct_of_severe"]["winner_below80"]
    # Hindsight interventions measure decision sensitivity, not achievable model gains.
    subs = c["subsets"]
    require(len(subs)==32)
    for row in subs.values():
        same(row["S"][0]-now, row["delta_S"][0])
        same(row["gain"][0]-row["harm"][0], row["delta_S"][0])
    same(subs["NC+DAC+EP+TTC+Comfort"]["S"][0], best)
    same(sum(v[0] for v in c["shapley_S"].values()), best-now)
    ep_split = {k:v["delta"] for k,v in ep["unconditional_log_weighted_points"].items()}
    same(sum(v[0] for v in ep_split.values()), subs["EP"]["delta_S"][0])
    same(joint["union_S"][0]+joint["uncovered"][0], best)
    dev = dict(S=now, oracle16=best, **bounds, severe=rare,
        capture_pct=p["capture_pct"]["formula_0.0"],
        full_minus_mean_19=full["differences"]["formula_0.0_minus_MeanParts"]["S"],
        alpha_minus_zero={a:p["differences"][f"formula_{a}_minus_formula_0.0"]["S"] for a in ("0.5","1.0")},
        ten_winners={k:joint[k][0] for k in ("union_S","distinct_slots","distinct_1_rate","unanimous_loss")},
        hindsight={k:dict(S=subs[k]["S"][0], delta=subs[k]["delta_S"]) for k in
                   ("NC","DAC","EP","TTC","DAC+TTC","NC+DAC+TTC")},
        hindsight_shapley=c["shapley_S"], EP_delta_by_safety=ep_split)
    swap = {}
    for split in ("one","pool16"):
        d = cache[split]
        original, shifted = (d["levels"][k]["S"][0] for k in (BASE, BASE+".swap"))
        delta = d["primary_minus"][BASE+".swap"]["S"]
        same(original-shifted, delta[0])
        swap[split] = dict(S=original, swapped_S=shifted, loss=delta)
    require(inn["frames"]==1646 and inn["logs"]==20 and set(inn["per_seed"])=={"19","37","71"})
    vals, dif = inn["levels"], inn["paired"]
    for name,v in vals.items():
        same(v["S"][0], sum(y[name]["S"][0] for y in inn["per_seed"].values())/3)
        delta = v["S"][0]-vals[BASE]["S"][0]
        same(delta, v["gained"][0]-v["given_back"][0])
        same(delta, sum(v[k][0] for k in ("rescue_delta","mid_delta","rest_delta")))
        if name != BASE:
            same(delta, dif[name+"_minus_base"]["S"][0])
    both = dif["both_minus_base"]
    same(-both["S"][0], sum(both[k+"_loss"][0] for k in ("gate","ttc","progress","comfort")))
    inner = dict(S={k:v["S"][0] for k,v in vals.items()}, screen=inn["inner_point_screen"],
        both_minus_base={k:both[k] for k in ("S","F","W","W90","changed","gained","given_back",
              "rescue_delta","mid_delta","rest_delta","new_collapse","gate_loss","ttc_loss","progress_loss")},
        other_delta_S={k:dif[k]["S"] for k in ("utility_minus_flat","both_minus_direct","blind_minus_direct")})
    return dict(at_commit="608420f31764fe2805d8f3b8bd8b17a09ac7ff13", inputs_sha256=sources,
        scope="Public aggregates. S in points, rates in %, changes in points, fraction in [0,1]. "
              "Triples are archived [mean, 95% log-bootstrap lower, upper]. Derived bounds are point estimates. "
              "Severe means true best >=90, winner <60. Never subtract between the three panels.",
        camera=inputs["camera"], ego_history_steps=inputs["ego_history_steps"],
        dev_256_rows_13_logs_keys_91_137=dev, other_cache_fixed_plans_cross_log_token_swap=swap,
        inner_1646_rows_20_logs_three_rotations_used_for_selection=inner)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = json.loads(json.dumps(compute(), allow_nan=False), parse_float=lambda x:round(float(x),8))
    if args.check:
        require(result==json.loads((HERE/"evidence26.json").read_bytes()), "evidence26.json mismatch")
        print("PASS 26: same-pool bounds, severe partition, substitutions, sequence swap and inner deltas")
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
