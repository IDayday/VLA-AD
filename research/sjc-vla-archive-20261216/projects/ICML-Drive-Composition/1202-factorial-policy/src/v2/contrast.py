"""Estimate paired effects with original scenes equally weighted and resample logs."""
import argparse
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ROOT.parents[1] / "Qwen-Drive/1126-batch1-baseline/resources/navhard-mapping.json"
METRICS = ("score", "no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound", "lane_keeping",
           "history_comfort", "two_frame_extended_comfort")
LEVELS = {(0,0,0):"aa",(0,0,1):"aab",(0,1,0):"aba",(0,1,1):"ext_ab",
          (1,0,0):"ext_ba",(1,0,1):"bab",(1,1,0):"bba",(1,1,1):"bb"}


def input_frames(dirs):
    frames = {}
    accepts = []
    for root in dirs:
        protocol = json.loads((root/"protocol.json").read_text())
        accept = json.loads((root/"acceptance.json").read_text())
        if accept["status"] != "accepted":
            raise ValueError("Unaccepted input")
        accepts.append((protocol["split"], protocol["seed"], accept["scenes"]))
        for cell in accept["cells"]:
            frame = pd.read_csv(root/f"{cell}.csv.gz", dtype={"token":str}).set_index("token").sort_index()
            if cell in frames and not frame.equals(frames[cell]):
                raise ValueError(f"Overlapping cell does not match: {cell}")
            frames[cell] = frame
    if len(set(accepts)) != 1 or any(not d.index.equals(frames["aa"].index) for d in frames.values()):
        raise ValueError("Input cohorts or seeds differ")
    return frames, accepts[0]


def group_values(frame, mapping):
    records = []
    for current, previous, second in mapping:
        values = []
        for i, first in enumerate((current,previous)):
            follow = frame.loc[[p[i] for p in second]]
            step1 = frame.loc[first, list(METRICS)].to_numpy(float)
            step2 = np.average(follow[list(METRICS)].to_numpy(float), weights=follow.weight, axis=0)
            values.append(step1*step2)
        item = dict(zip(METRICS, np.mean(values,axis=0), strict=True))
        records.append(dict(item, token=current, log_name=frame.at[current,"log_name"]))
    return pd.DataFrame(records).set_index("token").sort_index()


def contrasts(cells):
    quantities = {f"cell_{cell}": values for cell, values in cells.items()}
    aa, ab, ba, bb = (cells[x] for x in ("aa","ab","ba","bb"))
    quantities["native_delta"] = bb-aa
    for kind,ab,ba in (("4s",ab,ba),("5s",cells["ext_ab"],cells["ext_ba"])):
        quantities[f"{kind}_geometry"] = (ba-aa+bb-ab)/2
        quantities[f"{kind}_clock"] = (ab-aa+bb-ba)/2
        quantities[f"{kind}_geometry_minus_clock"] = ba-ab
        quantities[f"{kind}_interaction"] = bb-ab-ba+aa
        quantities[f"{kind}_absolute_interaction"] = abs(bb-ab-ba+aa)
    if set(LEVELS.values()) <= cells.keys():
        shape = aa.shape
        parts = []
        for i,key in enumerate(("geometry","distance","pace")):
            effect = np.zeros(shape,dtype=float)
            for subset in itertools.product(range(2),repeat=3):
                if subset[i]:
                    continue
                upper = list(subset)
                upper[i] = 1
                s = sum(subset)
                weight = math.factorial(s)*math.factorial(2-s)/6
                change = cells[LEVELS[tuple(upper)]]-cells[LEVELS[subset]]
                effect += weight*change
                quantities[f"simple_{key}_{''.join(str(v) for j,v in enumerate(subset) if j!=i)}"]=change
            parts.append(effect)
            quantities[f"shapley_{key}"]=effect
        if not np.allclose(np.sum(parts,axis=0),bb-aa, rtol=0,atol=1e-12,equal_nan=True):
            raise ValueError("Three-factor Shapley identity failed")
    return quantities


def estimate(values,groups,seed=12022027,reps=5000):
    # Each row is an official analysis unit. Draw the same logs simultaneously for every quantity.
    labels, inverse = np.unique(groups,return_inverse=True)
    finite = np.isfinite(values)
    sums = np.zeros((len(labels), values.shape[1]))
    counts = np.zeros_like(sums)
    np.add.at(sums,inverse,np.where(finite,values,0))
    np.add.at(counts,inverse,finite.astype(float))
    rng=np.random.default_rng(seed)
    boot=[]
    unique_weights = np.ones(len(labels))/len(labels)
    for begin in range(0,reps,128):
        weights=rng.multinomial(len(labels),unique_weights,size=min(128,reps-begin))
        denom=weights@counts
        boot.append(np.divide(weights@sums,denom,out=np.full(denom.shape,np.nan),where=denom>0))
    draws=np.concatenate(boot,axis=0)
    low,high=np.nanpercentile(draws,[2.5,97.5],axis=0)
    return np.nanmean(values,axis=0),low,high,finite.sum(axis=0),(counts>0).sum(axis=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dirs",nargs="+",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    frames,(split,seed,size)=input_frames(args.dirs)
    if split=="NAVHARD":
        mappings=list(json.loads(MAPPING.read_text()).values())
        frames={cell:group_values(frame,mappings) for cell,frame in frames.items()}
    all_rows=[]
    for metric in METRICS:
        cols=contrasts({cell:frame[metric].to_numpy(float)*100 for cell,frame in frames.items()})
        point,low,high,counts,logs=estimate(np.column_stack(list(cols.values())),frames["aa"].log_name.to_numpy())
        for i,name in enumerate(cols):
            all_rows.append(dict(metric=metric,quantity=name,mean=point[i],low=low[i],high=high[i],
                                 units=int(counts[i]),logs=int(logs[i])))
        for folder in args.dirs:
            check=json.loads((folder/"acceptance.json").read_text())["cells"]
            for cell,record in check.items():
                expected=record["value"] if metric=="score" else record["metric_values"][metric]
                value=point[list(cols).index(f"cell_{cell}")]
                if not np.isclose(expected,value,rtol=0,atol=1e-9):
                    raise ValueError(f"Official {cell} {metric}: {expected} vs reconstructed {value}")
    pd.DataFrame(all_rows).to_csv(args.output/"cluster-effects.csv",index=False)
    receipt=dict(status="accepted",split=split,seed=seed,frames=size,
                 analysis_units=len(frames["aa"]),logs=int(frames["aa"].log_name.nunique()),
                 cells=list(frames),effects=len(all_rows),bootstrap="5000 driving-log draws, scene or mapping-group weighted mean")
    (args.output/"cluster-effects.json").write_text(json.dumps(receipt)+"\n")
    print(receipt,flush=True)


if __name__=="__main__":
    main()
