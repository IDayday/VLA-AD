"""Rebuild the P1 score and coverage audit. Read archived aggregates only."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "noisemap27-intent-results" / "data"


def check(test, reason):
    if not test:
        raise ValueError(reason)


def same(a, b):
    check(math.isclose(a, b, rel_tol=0, abs_tol=2e-5), (a,b))


def partition(row):
    # F is a binary five-check pass, W is F and execution matches request.
    # R and WS are unconditional means of S*F and S*W. All values use a 100-point scale.
    v = {k: row[k][0] for k in ("S", "F", "R", "W", "WS", "W90", "zero", "S90", "severe")}
    s, f, r, w, ws = (v[k] for k in ("S", "F", "R", "W", "WS"))
    mass = [w, f-w, 100-f]
    paid = [ws, r-ws, s-r]
    lost = [n-p for n,p in zip(mass, paid)]
    same(sum(paid), s)
    same(sum(lost), 100-s)
    check(min(paid+lost) >= -2e-5 and lost[2]+2e-5 >= v["zero"], "stage mass")
    return dict(S=s, W90=v["W90"], S90=v["S90"], zero=v["zero"], severe=v["severe"],
                mass=mass, score=paid, loss=lost)


def change(new, old):
    pay = [a-b for a,b in zip(new["score"], old["score"])]
    save = [b-a for a,b in zip(new["loss"], old["loss"])]
    ds = new["S"]-old["S"]
    same(sum(pay), ds)
    same(sum(save), ds)
    return dict(delta_S=ds, score_change=pay, loss_reduction=save)


def live_audit(d):
    check(d["keys"] == [91,137,*range(270101,270107)], "keys")
    rows = d["splits"]["new"]["levels"]
    chosen = ("native/off", "Dense4096/off", "value/off", "winner/off", "regret/off",
              "Dense4096/control", "Dense4096/good", "Dense4096/neg")
    levels = {k:partition(rows[k]) for k in chosen}
    for k in chosen:
        # All live routes for the same generator face the same forced-eight reference.
        ref = rows["Dense4096/"+k.split("/")[1]]
        v = levels[k]
        v["forced_8_best"] = v["S"]+rows[k]["gap"][0]
        same(v["forced_8_best"], ref["S"][0]+ref["gap"][0])
    v = levels["Dense4096/off"]
    target = 93
    gap = v["forced_8_best"]-v["S"]
    check(gap>0 and v["S"] < target, "reference")
    return dict(
        scope="256 frames, 13 logs, six new control keys, single decode. Forced eight compare all requests "
              "at the same key. Different batch widths cause small numerical differences. Realized outcomes "
              "are not visible when routing, so the forced maximum is only a diagnostic.",
        levels=levels,
        V_minus_native=change(v, levels["native/off"]),
        winner_minus_V=change(levels["winner/off"],v),
        V_D0_minus_V_neg=change(v, levels["Dense4096/neg"]),
        forced_8_best_D0_minus_neg=v["forced_8_best"]-levels["Dense4096/neg"]["forced_8_best"],
        V_batch_abs_S=rows["Dense4096/off"]["batch_abs_S"][0],
        target=target, needed_fraction_of_realized_gap_pct=100*(target-v["S"])/gap,
        V_optimistic_bounds=dict(
            assumption="Change only the specified old subset to 100. Keep everything else unchanged. "
                       "Subsets overlap. These bounds must not be summed.",
            only_severe=v["S"]+v["severe"], only_zero=v["S"]+v["zero"],
            only_W=v["S"]+v["loss"][0], only_F=v["S"]+sum(v["loss"][:2])))


def redraw_audit(t, panel):
    keys = ["Dense4096", "winner_cyclic3", "mean_cyclic3", "repeat_cyclic3", "ws_cyclic3",
            "mean8", "repeat8", "mean32", "repeat32", "ws32"]
    levels = {k:partition(t["levels"][k]) for k in keys}
    for k in ("S", "F", "R", "W", "WS"):
        same(t["levels"]["Dense4096"][k][0], panel["levels"]["Dense4096"][k][0])
    paired = {}
    for n in ("_cyclic3", "8", "32"):
        r = t["vs_mean"]["repeat"+n]
        paired[n] = {k:r[k] for k in ("S", "W", "WS", "W90")}
        same(r["S"][0], levels["repeat"+n]["S"]-levels["mean"+n]["S"])
    return dict(
        scope="Same 256 frames and 13 logs. First 32 keys supply privileged feedback. Last 16 keys "
              "estimate single-request quality out of key. Cyclic triples are overlapping windows, "
              "averaged within frame. Do not subtract from six-key live results.",
        levels=levels,
        vs_V={k:change(levels[k], levels["Dense4096"]) for k in keys[1:]},
        repeat_minus_mean_archived_paired_95pct=paired)


def coverage(d):
    def arm_stats(arm):
        v = d["actors"][arm]["vs_d0_eight"]["total"]
        all_, rare = v["all"], v["rare"]
        for u in (all_, rare):
            check(u["lost"]+u["kept"] == u["old"] and u["recovered_other_key"]<=u["lost"],"retention")
        check(all_["kept"]+all_["added"]==all_["now"],"count")
        # An original success has exactly one associated cell if its cell was rare.
        def stats(u):
            lost = u["lost"]-u["recovered_other_key"]
            return dict(original=u["old"], lost_same_key=u["lost"], no_recovery=lost,
                        no_recovery_pct=100*lost/u["old"])
        return dict(net_same_key=all_["added"]-all_["lost"], all_successes=stats(all_), rare_cells=stats(rare))
    return {k:arm_stats(k) for k in ("good","control")}


def audit():
    hashes = {}
    def read(stem):
        raw = (DATA/(stem+".json")).read_bytes()
        hashes[stem]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    d, t, p, a = map(read, ("delivery", "teacher27", "panel", "targets"))
    check(d["frames"] == t["frames"] == p["frames"] == 256 and
          d["logs"] == t["logs"] == p["logs"] == 13, "population")
    idn = read("identity")
    check(d["weights"]["Dense4096"] == t["Dense4096_V_sha"] == p["weights"]["Dense4096"]
          and idn["equal"] and d["weights"]["off"] == idn["archive"]
          and t["generator_sha"] == idn["frozen"],"checkpoint")
    groups = {}
    for fold in ("forced", "extra"):
        c = read("coverage-"+fold)
        check(c["keys"] == d["keys"] and all(c["weights"][k]==d["weights"][k] for k in ("off","good","control")),
              "coverage")
        groups[fold] = dict(frames=c["frames"], logs=c["logs"], arms=coverage(c))
    support = a["pairs"]
    diff = round(support*(1-a["matched"]["control_equal_score_fraction"]))
    return dict(
        source="ddb1a9f20898c517dfbf111676000674e1529858", sha256=hashes,
        legend="Arrays ordered [F and executed as requested, F but other class, fails F]. "
               "F means NC, DAC, TTC, comfort and DDC all pass. mass is percentage, score is "
               "unconditional PDMS contribution, loss = mass - score. Sum score changes OR loss "
               "reductions to get delta S. The two accounts have different baselines and cannot be "
               "combined. Membership can change between policies. Log-balanced point estimates, "
               "not causal effects. Only explicitly archived intervals are shown.",
        live=live_audit(d), redraw=redraw_audit(t,p),
        support=dict(training_cells=a["cells"], eligible=support, score_different=diff,
                     score_different_pct=100*diff/a["cells"],
                     note="Unweighted training cells. Equal score need not imply equal coordinates."),
        retention=dict(scope="Forced eight keys, raw counts. All successes count frame-request-key triples. "
                             "Rare cells are frame-request pairs with exactly one D0 W90. No recovery means "
                             "loss on the original key and no W90 on any of the other seven. Not independent trials.",
                       groups=groups))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    report = audit()
    if ap.parse_args().check:
        check(report==json.loads((HERE/"review_p1.json").read_bytes()),"review drift")
        print("PASS P1 score partitions, headroom, supervision and retention")
    else:
        print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
