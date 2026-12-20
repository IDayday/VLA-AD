"""Point-estimate arithmetic on locked receipts. No private labels or new evaluations."""
import argparse
from pathlib import Path
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/"noisemap23-scorer-results"
COMMIT = "1c8aeb4e34c163cd2395dd5c119b6e42e1317b69"


def compute():
    hashes = {}
    def load(rel):
        buf = (ROOT/rel).read_bytes()
        hashes[rel] = hashlib.sha256(buf).hexdigest()
        return json.loads(buf)
    def close(a,b):
        if not math.isclose(a,b,abs_tol=2e-5):
            raise ValueError((a,b))
    tag = "Dense4096"
    live = load(tag+"/actual-16.json")
    raw = load(tag+"/pool.json")
    k1 = load(tag+"/actual-1.json")
    cache = load(tag+"/cache.json")
    m = raw["levels"][raw["primary"]]
    def val(t):
        return m[t][0]
    s = val("S")
    goal = 93.
    delta = goal-s
    close(live["levels"][tag]["S"][0],s)
    close(val("oracle_S"),s+val("regret"))
    close(val("regret"),val("within_loss")+val("class_loss"))
    close(val("regret"),sum(val("net_"+t+"_loss") for t in ("gate","progress","ttc","comfort")))
    close(val("regret"),sum(val(t+"_loss") for t in ("missed90","no90","already90")))
    close(val("miss90"),val("reachable_top4")+val("missed_top4"))
    close(live["differences"][tag+".one"]["S"][0],s-k1["levels"][tag]["S"][0])
    ceilings = {}
    for n,k in [(2,"top2_ceiling"),(4,"top4_ceiling"),(8,"top8_ceiling"),(16,"oracle_S")]:
        ceilings[str(n)] = dict(ceiling=m[k],required_fraction_of_available_gain=delta/(val(k)-s),
                                 possible_at_point_estimate=val(k)>=goal)
    one = cache["one"]["levels"][tag]
    half = "formula_0.5_minus_formula_0.0"
    close(raw["switch"][half]["within_change"][0],0.)
    snapshot = {}
    for path in sorted(ROOT.glob("*/pool.json")):
        d = load(str(path.relative_to(ROOT)))
        prev = d["primary"]
        snapshot[path.parent.name] = dict(base=d["levels"][prev]["S"][0],
                 half=d["differences"][prev.split("_")[0]+"_0.5_minus_"+prev]["S"],
                 full=d["differences"][prev.split("_")[0]+"_1.0_minus_"+prev]["S"])
    arms = {}
    for path in sorted(ROOT.glob("*/actual-16.json")):
        name = path.parent.name
        arms[name] = {k:load(name+"/actual-"+k+".json")["levels"][name]["S"] for k in ("1","16")}
    assert len(arms)==14 and len(snapshot)==12
    return dict(source=COMMIT,source_sha256=hashes,arms=arms,primary=tag,
        scope="13 dev logs. 91/137 live K16. Arithmetic on point estimates only. Top K is by trajectory.",
        goal=goal,remaining=delta,candidate_ceiling=ceilings,
        perfect_within_current_request=s+val("within_loss"),
        repair_all_below60_if_90_available=s+val("rescue_below60"),
        class_oracle_fraction=val("class_loss")/val("regret"),
        pools_with_alpha_controls=snapshot,
        half_shift=dict(chosen_class_within_loss_delta=raw["differences"][half]["within_loss"],
                        change_in_within_rule=raw["switch"][half]["within_change"]),
        K16_minus_K1=live["differences"][tag+".one"]["S"],
        cache_only=dict(held16=one["S"],feedback32_delta=one["reference32_minus_chosen"],
                        privileged=one["S"][0]+one["reference32_minus_chosen"][0],
                        agreement=one["agreement_ref32"],K16=cache["pool16"]["levels"][tag]["S"]),
        details={k:m[k] for k in ("S","W","F","W90","supplyW90","supply90","miss90","within_loss",
                     "class_loss","regret","net_gate_loss","net_ttc_loss","net_progress_loss",
                     "rescue_below60","large_loss","missed90_loss","no90_loss","already90_loss")})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    r = compute()
    if a.check:
        if json.loads((HERE/"evidence.json").read_bytes())!=r:
            raise RuntimeError("aggregate mismatch")
        print("PASS paired receipts and target arithmetic")
    else:
        print(json.dumps(r,indent=1,allow_nan=False))
