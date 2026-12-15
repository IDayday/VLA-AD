"""Independently rebuild cohort evidence from manifests, physical cells and actual VLA plans."""

import argparse
import csv
from pathlib import Path
import time

import numpy as np

from feedback_data import TASK, save_json
from motion_observed import read

ROOT=TASK/"inputs/world-motion"
OUT=TASK/"results/motion-evidence"


def ci_factory(groups):
    groups, ix=np.unique(groups,return_inverse=True)
    n=len(groups)
    bootstrap=np.random.default_rng(82061).multinomial(n,np.full(n,1/n),size=4000)
    denom=bootstrap@np.bincount(ix)
    def interval(values):
        values=np.asarray(values,dtype=float)
        totals=bootstrap@np.bincount(ix,weights=values)
        return {"mean":float(values.mean()),"ci95":np.quantile(totals/denom,[.025,.975]).tolist()}
    return interval


def summarize(rows,fields):
    ci=ci_factory([x["group"] for x in rows])
    return {"cases":len(rows),"groups":len({x["group"] for x in rows}),
            **{k:ci([x[k] for x in rows]) for k in fields}}


def csv_table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def groups(rows):
    return {"all":rows,"development":[r for r in rows if r["fold"]<3],
            "calibration":[r for r in rows if r["fold"]==3],
            "heldout":[r for r in rows if r["fold"]==4],
            **{d:[r for r in rows if r["group"].split("/")[0]==d]
               for d in sorted({r["group"].split("/")[0] for r in rows})}}


def physical(menu,profile,cases):
    name="common-menu" if menu=="fixed" else "qwen-menu"
    data={r["id"]:r for r in read(TASK/f"results/world-motion/{name}.json")["rows"]}
    horizons=["h4","h6" if menu=="fixed" else "h2"]
    buckets={}
    for horizon in horizons:
        rows=[]
        for case in cases:
            k=case.get("parent_id",case["id"])
            y=data[k][horizon]
            hits=np.asarray(y["contact"],dtype=bool)
            distance=np.asarray(y["path_metres"])
            metres=(~hits)*distance[None,:]
            r=100*metres/max(distance.max(),1e-8)
            if not np.allclose(r,y["score"],atol=1e-8):raise ValueError("Score/return disagreement")
            d=r[:,1]-r[:,0]
            best=metres.mean(0).max()
            oracle=metres.max(1).mean()
            gain=r.max(1).mean()-r.mean(0).max()
            if not np.isclose(gain,y["information_value_pp"]):raise ValueError("Opportunity disagreement")
            rows.append({"id":case["id"],"group":case["group"],"fold":case["fold"],"gap_kind":case["gap_kind"],
                         "strict_reversal":int(d[0]*d[1]<0),"opportunity_pp":gain,"best_fixed_pp":r.mean(0).max(),
                         "oracle_pp":r.max(1).mean(),"opportunity_m":oracle-best,"best_fixed_m":best,
                         "oracle_m":oracle,"all_actions_contact_slow":int(hits[0].all()),
                         "all_actions_contact_fast":int(hits[1].all()),
                         "proceed_slow_m":metres[0,0],"yield_slow_m":metres[0,1],
                         "proceed_fast_m":metres[1,0],"yield_fast_m":metres[1,1]})
        fields=list(rows[0])[4:]
        csv_table(OUT/f"{menu}-{profile}-{horizon}.csv",rows)
        buckets[horizon]={key:{**summarize(records,fields),"reversals":sum(r["strict_reversal"] for r in records)}
                         for key,records in groups(rows).items()}
    return buckets


def raw(head,profile,cases):
    rows=[]
    for case in cases:
        receipt=read(TASK/f"results/motion-native/{head}"/(case["id"]+".json"))
        if receipt["group"]!=case["group"] or len(receipt["seeds"])!=1:raise ValueError("Identity/draw mismatch")
        draw=next(iter(receipt["seeds"].values()))
        if draw["worlds"]!=["slow","fast"] or draw["plans"]!=["slow","fast","repeated-current"]:
            raise ValueError("Native action order changed")
        hits=np.asarray(draw["foreground_contact"],dtype=bool)
        metres=(~hits)*np.asarray(draw["untruncated_metres"])[None,:]
        r=metres/draw["reference_metres"]*100
        if not np.allclose(r,draw["scores_pp_of_nominal_proceed"]):raise ValueError("Native payoff disagreement")
        matched=metres[[0,1],[0,1]].mean()
        fixed=metres[:,:2].mean(0).max()
        repeat=metres[:,2].mean()
        crossed=metres[[0,1],[1,0]].mean()
        gain=matched-fixed
        generic=fixed-repeat
        if not np.isclose(matched-repeat,gain+generic):raise ValueError("Baseline decomposition failed")
        rows.append({"id":case["id"],"group":case["group"],"fold":case["fold"],
                     "matched_m":matched,"crossed_m":crossed,"fixed_m":fixed,"repeat_m":repeat,
                     "matched_minus_repeated_m":matched-repeat,"matched_minus_best_fixed_m":gain,
                     "matched_minus_crossed_m":matched-crossed,"best_fixed_minus_repeated_m":generic,
                     "matched_minus_best_of_three_m":matched-metres.mean(0).max(),
                     "native_menu_opportunity_m":metres[:,:2].max(1).mean()-fixed,
                     "matched_contact":hits[[0,1],[0,1]].mean(),"repeated_contact":hits[:,2].mean(),
                     "same_reasoning":int(draw["same_text"]),"mean_native_plan_xy_dist_m":draw["mean_plan_xy_difference_m"],
                     "unique_positive":int(gain>1e-6),"unique_negative":int(gain< -1e-6)})
    csv_table(OUT/f"raw-{head}-{profile}.csv",rows)
    return {key:summarize(rs,list(rows[0])[3:]) for key,rs in groups(rows).items()}


def run(wait):
    manifests={p:read(ROOT/f)["cases"] for p,f in (("constant","manifest.json"),("endpoints","equal-endpoints.json"))}
    results={"fixed":{p:physical("fixed",p,c) for p,c in manifests.items()}}
    save_json(OUT/"physical-fixed.json",results["fixed"])
    def complete():
        return ((TASK/"results/world-motion/qwen-menu.json").exists() and all(
            (TASK/f"results/motion-native/{h}"/(case["id"]+".json")).exists()
            for h in ("il","rl") for cs in manifests.values() for case in cs))
    while not complete():
        if not wait:return
        time.sleep(20)
    results["qwen_menu"]={p:physical("qwen",p,c) for p,c in manifests.items()}
    results["raw"]={h:{p:raw(h,p,c) for p,c in manifests.items()} for h in ("rl","il")}
    save_json(OUT/"summary.json",results)
    print("Earned gains, static gaps, matched current-frame repeats and physical choice validated",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait",action="store_true")
    run(p.parse_args().wait)
