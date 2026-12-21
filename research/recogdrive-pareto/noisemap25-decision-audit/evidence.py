"""Public, CPU-only identities. No inference and no hidden per-row labels."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "noisemap24-intent-results"
PARENT = "Dense4096"
ARMS = ("flat", "pair", "intent")
METRICS = ("S", "mae", "selected_bias", "top4_ceiling", "within3", "large_loss",
           "net_gate_loss", "net_ttc_loss", "net_progress_loss", "rescue_below60",
           "oracle_S", "avoidable_low", "miss90", "missed90_loss", "supply90", "S90",
           "missed_top4", "reachable_top4", "F", "W", "W90")


def require(ok):
    if not ok:
        raise ValueError("inconsistent public evidence")


def same(x, y):
    require(math.isclose(x, y, rel_tol=0, abs_tol=3e-5))


def compute():
    inputs = {}

    def read(p):
        b = (ROOT / p).read_bytes()
        inputs[p] = hashlib.sha256(b).hexdigest()
        return json.loads(b)

    s = read("seeds.json")
    r = {k: v[0] for k, v in read("routing.json")["metrics"].items()}
    old = s["levels"][PARENT]["S"][0]
    same(old, r["S"])
    same(r["oracle_S"]-old, r["local_loss"]+r["global_loss"])
    same(r["winners_oracle"]-old, r["global_loss"])
    caps = {}
    histories, pools = {}, {}
    for seed, measures in s["by_seed"].items():
        gain = 0
        for arm in ARMS:
            tag = ("D" if seed=="19" else "D"+seed)+"_"+arm
            fit = read(tag+"/fit.json")
            require(fit["complete"] and fit["meta"]["seed"]==int(seed)
                    and fit["meta"]["arm"]==arm and len(fit["history"])==4)
            histories.setdefault(arm, []).append(fit["history"])
            lev = read(tag+"/pool.json")["levels"]
            pools.setdefault(arm, []).append({k: lev[tag][k][0] for k in METRICS})
            base = {k: lev[PARENT][k][0] for k in METRICS}
            require(pools.setdefault(PARENT, [base])[0]==base)
            delta = measures[arm+"_minus_"+PARENT]
            same(lev[tag]["S"][0]-old, delta["gained"][0]-delta["given_back"][0])
            gain += delta["gained"][0]
        caps[seed] = old + gain
    require(set(caps)=={"19","37","71"})
    result = {}
    for arm, group in pools.items():
        avg = {k: mean(i[k] for i in group) for k in METRICS}
        levels = s["levels"][arm]
        same(avg["S"], levels["S"][0])
        same(avg["miss90"], avg["missed_top4"]+avg["reachable_top4"])
        same(avg["miss90"], avg["supply90"]-avg["S90"])
        avg.update(
            oracle_if_rescue_only=avg["S"]+avg["rescue_below60"],
            oracle_if_everything_except_rescue=avg["oracle_S"]-avg["rescue_below60"],
            rescue_share_of_gap=avg["rescue_below60"]/(avg["oracle_S"]-avg["S"]),
            mean_rescue_regret=100*avg["rescue_below60"]/avg["avoidable_low"],
            other_miss90_loss=avg["missed90_loss"]-avg["rescue_below60"],
            required_fraction_miss90_only=(93-avg["S"])/avg["missed90_loss"],
            match_given_F=100*avg["W"]/avg["F"])
        if arm!=PARENT:
            gain, loss = (levels[k][0] for k in ("gained","given_back"))
            same(avg["S"]-old, gain-loss)
            avg.update(gained=gain, given_back=loss, parent_plus_one_oracle=old+gain,
                       changed_pct=levels["cross_class"][0]+levels["swap_inside"][0])
            for k in ("selected_bias","mae"):
                avg[k+"_higher_count"] = sum(i[k]>base[k] for i in group)
            for family, key in (("train","all_S"), ("train","gaps"), ("val","free_S")):
                avg[family+"_"+key] = [mean(h[j][family][key] for h in histories[arm]) for j in range(4)]
        result[arm] = avg
    val = [m["val"] for hs in histories.values() for h in hs for m in h]
    require(len(val)==36)
    inner = {"checks":len(val), "base_S":val[0]["base_S"]}
    for v in val:
        same(v["base_S"], inner["base_S"])
    for k in ("free_S","leaders_S"):
        ds = [v[k]-v["base_S"] for v in val]
        inner[k] = {"wins":sum(x>0 for x in ds), "min_delta":min(ds), "max_delta":max(ds)}
    bound = mean(caps.values())
    return dict(source="11967f0", percentages_or_points_except_train_losses=True, inputs=inputs,
                levels=result, inner=inner, parent_plus_three_winner_upper_by_seed=caps,
                mean_upper=bound, min_shortfall_to_93=93-bound,
                target_fraction_of_full_gap=(93-old)/r["regret"],
                target_fraction_of_representative_gap=(93-old)/r["global_loss"],
                representative_fraction_of_full_gap=r["global_loss"]/r["regret"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    out = compute()
    if parser.parse_args().check:
        require(out==json.loads((HERE/"evidence.json").read_bytes()))
        print("PASS public scorer identities")
    else:
        print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
