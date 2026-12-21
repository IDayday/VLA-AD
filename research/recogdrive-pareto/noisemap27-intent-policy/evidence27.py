"""Audit frozen pools using only published summaries from 21, 23 and 26. No model selection."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "noisemap26-visual-results"
REF = "7d7a93d0612f9bbb3fbb94ff4f9c35effceca048"
ARMS = ("current", "history")
LOSSES = ("gate_loss", "ttc_loss", "progress_loss", "comfort_loss")


def require(cond, label):
    if not cond:
        raise ValueError(label)


def same(a, b):
    require(math.isclose(a, b, rel_tol=0, abs_tol=2e-5), (a, b))


def select(d, names):
    return {k: d[k] for k in names.split()}


def decompose(parent, scores, deltas):
    """Report ratios of weighted means, not means of per-scene ratios."""
    p = {k:v[0] for k,v in parent.items() if v is not None}
    x = {k:v[0] for k,v in scores.items() if v is not None}
    for k in ("random_S","oracle_S","supply90","rescue_share","pair_parent80_support"):
        same(p[k],x[k])
    for k,v in deltas.items():
        if v is not None:
            same(v[0], x[k] if k.endswith("_support") else x[k]-p[k])
    same(p["severe"],x["rescue_share"])
    change = x["S"]-p["S"]
    same(change, x["gained"]-x["given_back"])
    same(change, x["rescue_delta"]+x["mid_delta"]+x["rest_delta"])
    same(x["S"]+sum(x[k] for k in LOSSES),100)
    credits = {k:p[k]-x[k] for k in LOSSES}
    same(sum(credits.values()),change)
    same(x["joint_oracle"],p["S"]+x["gained"])
    fixed = p["severe"]+x["new_collapse"]-x["severe"]
    require(0 <= x["rescue_to90"] <= fixed <= p["severe"], "severe mass")
    require(0 < x["gained"] and x["severe"] > 0, "undefined ratio")
    return dict(
        change_components_positive_is_better=credits,
        fixed_severe_to_at_least_60_pp=fixed,
        introduced_severe_pp=x["new_collapse"],
        net_severe_change_pp=x["severe"]-p["severe"],
        fixed_share_of_previous_severe_pct=100*fixed/p["severe"],
        severe_winners_predicted_at_least_80_pct=100*x["high_Q_severe"]/x["severe"],
        net_change_per_gross_gain_pct=100*change/x["gained"],
        net_fraction_of_parent_remaining_gap_pct=100*change/(p["oracle_S"]-p["S"]),
        uniform_to_best_captured_pct=100*(x["S"]-x["random_S"])/(x["oracle_S"]-x["random_S"]),
        parent_plus_arm_perfect_switch=scores["joint_oracle"],
        gross_and_subgroup_contributions=select(scores,
            "gained given_back rescue_delta mid_delta rest_delta rescue_to90 new_collapse"),
        paired_changes=select(deltas, "S F W WS W90 mae bias severe changed pair_TTC_gate "
            "pair_parent80 pair_same pair_cross pair_polar gate_loss ttc_loss progress_loss comfort_loss"))


def compute():
    files = {}

    def read(path):
        data = (SOURCE/path).read_bytes()
        files[path] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    dev = read("dev-parent.json")
    dense = read("dense/inner-19.json")
    rank = read("dense/decision.json")
    camera = read("dev-camera.json")
    require(dense["seeds"]==[19] and dense["frames"]==1646 and dense["logs"]==20, "inner panel")
    require(dense["reference_sha"]==dev["parent_sha"] and camera["rows"]==256, "parent or rows")
    old = dev["parent"]
    top = old["oracle_S"][0]
    base = old["S"][0]
    uniform = old["random_S"][0]
    same(top-base, old["regret"][0])
    require(uniform < base < top, "uniform/parent/oracle order")
    dev_levels = {"parent":old}
    dev_details = {}
    cap = base
    for arm in ARMS:
        panel = read(f"dev-exploratory-{arm}.json")
        require(panel["seeds"]==[19] and panel["arm"]==arm and panel["parent"]==old
                and panel["parent_sha"]==dev["parent_sha"] and panel["visual"]==camera["identity"]
                and panel["weights"]=={arm+"-19":dense["locked"][arm+"-19"]}, "development identity")
        v = panel["levels"]
        dev_levels[arm] = v
        dev_details[arm] = decompose(old,v,panel["delta"])
        cap += v["gained"][0]
    # For each key, max(s0,s1,s2) = s0 + g1 + g2 - min(g1,g2), gi=(si-s0)+.
    # Marginal means of g1 and g2 are available. Their overlap requires joint records.
    lower = max(dev_levels[a]["joint_oracle"][0] for a in ARMS)
    require(lower<=cap and lower<=top,"bounds")
    development = dict(
        scope="Reused dev pool, 256 frames, keys 91/137, 13 logs. Exploratory cached rescoring only.",
        levels={a:select(v,"S F W WS W90 severe random_S oracle_S pair_TTC_gate pair_parent80 "
                          "pair_parent80_support pair_polar ttc_loss") for a,v in dev_levels.items()},
        parent_uniform_to_best_captured_pct=100*(base-uniform)/(top-uniform),
        by_arm=dev_details,
        perfect_choice_among_three_existing_winners=dict(
            lower=lower, upper=min(top,cap), sum_gain_upper=cap,
            max_overlap_compatible_with_93_points=cap-93,
            definition="Actual three-winner oracle = sum_gain_upper minus mean min(g_current,g_history). "
                       "Only positive changes count toward overlap. This is not an all-slot fusion bound."))
    levels,diff = dense["levels"],dense["deltas"]
    inside = dict(scope="Inner validation, 1646 frames, three rotations, 20 logs, used for checkpoint choice.",
                  S_by_arm={a:v["S"] for a,v in levels.items()},
                  by_arm={a:decompose(levels["parent"],levels[a],diff[a+"_minus_parent"]) for a in ARMS},
                  comparisons={k:select(diff[k],"S severe pair_parent80 pair_TTC_gate pair_DAC_nc") for k in
                    ("vlm_minus_state","current_minus_vlm","history_minus_current",
                     "history_minus_visual","sides_minus_history")},ranking={})
    for name in ("parent",*ARMS):
        r = rank[name]
        same(levels[name]["S"][0],r["selected"][0])
        require(r["selected"][0]<=r["top2_oracle"][0]<=r["top4_oracle"][0]<=levels[name]["oracle_S"][0],
                "ranking")
        require(0<=r["top2_repair"][0]<=levels[name]["severe"][0],"repair")
        inside["ranking"][name] = dict(**select(r,"top2_oracle top4_oracle top2_repair gap_lt5 runner_gain30"),
            severe_recoverable_to_90_by_runner_up_pct=100*r["top2_repair"][0]/levels[name]["severe"][0])
    one = read("../noisemap23-scorer-results/Dense4096/cache.json")["one"]["levels"]["Dense4096"]
    native = read("../noisemap21-direct-results/cache.json")["one"]["levels"]["D0"]
    fit = read("../noisemap23-scorer-results/Dense4096/fit.json")
    redraw = dict(
        scope="Separate 48-key D0 replay. Last sixteen draws measure a single request, no reranking.",
        native=native["S"], dense=one["S"], mean32_minus_dense=one["reference32_minus_chosen"],
        same_request_as_mean32_pct=one["agreement_ref32"], dense_bias=one["selected_bias"],
        mean32=one["S"][0]+one["reference32_minus_chosen"][0],
        feedback_scores_for_mean32=32*8, separate_inner_dense=fit["best"]["one"]["S"])
    same(redraw["mean32"],93.617883)
    same(redraw["separate_inner_dense"],89.52110)
    development["fraction_of_remaining_gap_needed_to_reach_93_pct"] = 100*(93-base)/(top-base)
    return dict(source=REF,sha256=files,seed=19,development=development,inner=inside,redraw=redraw,
                notes="Triples are original [mean, lower, upper] log-bootstrap 95% intervals. Derived scalar "
                      "ratios and bounds are point estimates. PDMS is in points and rates in percent. "
                      "Severe: a >=90 option exists but the chosen score is <60. No comparison across panels.")


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return round(v,8) if isinstance(v,float) else v


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data = rounded(compute())
    if ap.parse_args().check:
        require(data==json.loads((HERE/"evidence27.json").read_bytes()),"archive drift")
        print("PASS 27: frozen scores, severe transitions, component identities, switch bounds, inner ranks")
    else:
        print(json.dumps(data,sort_keys=True,allow_nan=False,indent=2))
