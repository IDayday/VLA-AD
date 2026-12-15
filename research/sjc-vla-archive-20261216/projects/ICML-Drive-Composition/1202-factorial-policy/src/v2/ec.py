"""Audit official adjacent-plan extended comfort gates and their contributions to row scores."""
import argparse
import gzip
import importlib.util
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from contrast import estimate

spec=importlib.util.spec_from_file_location("composition_v2",Path(__file__).with_name("score.py"))
runner=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=runner
spec.loader.exec_module(runner)
FIELDS=("acceleration","jerk","yaw_rate","yaw_accel")


def pairs(raw,split):
    if split=="NAVHARD":
        output=[]
        for a,b,secondary in runner.read_json(runner.MAPPING).values():
            output.extend([(a,b),*(tuple(pair) for pair in secondary)])
        return output
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    return list(infer_start_adjacent_mapping(raw).items())


def decompose(raw,split):
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as metric
    bounds=np.array([getattr(metric,key+"_threshold") for key in FIELDS])
    by_gap=defaultdict(list)
    for now,previous in pairs(raw,split):
        gap=raw.at[now,"start_time"]-raw.at[previous,"start_time"]
        if not 0<gap<0.55:
            raise ValueError(f"Invalid adjacent-pair gap {gap}")
        by_gap[round(gap/0.1)].append((now,previous))
    groups=[]
    for overlap,items in by_gap.items():
        for idx in range(0,len(items),384):
            batch=items[idx:idx+384]
            current=np.stack([raw.at[a,"ego_simulated_states"][:-overlap] for a,b in batch])
            past=np.stack([raw.at[b,"ego_simulated_states"][overlap:] for a,b in batch])
            time=np.arange(current.shape[1])*0.1
            first,second=metric.extract_features(current,time),metric.extract_features(past,time)
            values=np.column_stack([metric.calculate_rms(first[key]-second[key]) for key in FIELDS])
            passed=values<=bounds
            reference=metric.ego_is_two_frame_extended_comfort(current,past,time)
            if not np.array_equal(reference,passed.all(axis=1)):
                raise ValueError("RMS gate reconstruction differs from official comfort helper")
            result=pd.DataFrame(values,columns=FIELDS)
            result["token"]=[a for a,b in batch]
            result["previous"]=[b for a,b in batch]
            result["fail_mask"]=(~passed) @ (1<<np.arange(len(FIELDS)))
            result["ec"]=reference.astype(float)
            groups.append(result)
    return pd.concat(groups,ignore_index=True).set_index("token",drop=False).sort_index(),bounds


def load_raw(folder):
    rows=[]
    for f in sorted((folder/"raw").glob("*.pkl.gz")):
        data=runner.file_bytes(f)
        meta=runner.read_json(f.with_suffix(".json"))
        if runner.digest(data)!=meta["sha256"]:
            raise ValueError(f"Corrupt states in {f}")
        rows.extend(pickle.loads(gzip.decompress(data)))
    return pd.DataFrame.from_records(rows)


def score_changes(raw,components,expected):
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    if not components.index.equals(expected.dropna(subset=["two_frame_extended_comfort"]).index.sort_values()):
        raise ValueError("Official set of one-stage EC rows was not reconstructed")
    if not np.array_equal(components.ec.to_numpy(),expected.loc[components.index,"two_frame_extended_comfort"].to_numpy()):
        raise ValueError("Official EC bits differ from gate reconstruction")
    series=dict(score=expected.score)
    masks=components.fail_mask.to_numpy()
    raw=raw.copy()
    for key,bits in [("all",0b1111),*(("drop_"+field,15^(1<<i)) for i,field in enumerate(FIELDS)),("disable_weight",None)]:
        raw["two_frame_extended_comfort"]=np.nan
        if bits is not None:
            raw.loc[components.index,"two_frame_extended_comfort"]=((masks & bits)==0).astype(float)
        counter=compute_final_scores(raw)["score"].sort_index()
        if key=="all" and not np.allclose(counter,expected.score,rtol=0,atol=1e-12):
            raise ValueError("Official score changed when recalculating all four EC gates")
        series[key]=counter
    return pd.DataFrame(series)


def pair_metrics(comp):
    mask=comp.fail_mask.to_numpy()
    failures=np.column_stack([(mask & (1<<i))!=0 for i in range(4)])
    number_failed=failures.sum(axis=1)
    fields={"ec":comp.ec.to_numpy()}
    for i,key in enumerate(FIELDS):
        fail=failures[:,i]
        fields[key+"_fail"]=fail.astype(float)
        fields[key+"_sole_fail"]=(fail & (number_failed==1)).astype(float)
        fields[key+"_attributed_failure"]=fail/np.maximum(1,number_failed)
        fields[key+"_rms"]=comp[key].to_numpy()
    return pd.DataFrame(fields,index=comp.index)


def effects(frames,groups):
    reference=frames["aa"]
    all_values={}
    for metric in reference:
        for cell,frame in frames.items():
            if not frame.index.equals(reference.index):
                raise ValueError("Pair ordering changed across policies")
            unit=1.0 if metric.endswith("_rms") else 100.0
            all_values[(metric,cell)]=frame[metric].to_numpy()*unit
        all_values[(metric,"bb_minus_aa")]=all_values[metric,"bb"]-all_values[metric,"aa"]
    point,low,high,counts,logs=estimate(np.column_stack(list(all_values.values())),groups)
    return pd.DataFrame([dict(metric=metric,quantity=cell,mean=point[i],low=low[i],high=high[i],
                         analysis_units=int(counts[i]),logs=int(logs[i])) for i,(metric,cell) in enumerate(all_values)])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dirs",type=Path,required=True,nargs="+")
    parser.add_argument("--output",type=Path,required=True)
    opts=parser.parse_args()
    opts.output.mkdir(parents=True,exist_ok=True)
    os.environ.update(MPLCONFIGDIR=str(opts.output/"cache"),XDG_CACHE_HOME=str(opts.output/"cache"))
    sys.path.insert(0,str(runner.HELPER))
    from score import runtime
    runtime(2)
    os.environ["NAVSIM_EXP_ROOT"]=str(opts.output)
    raw_metrics={}
    ablations={}
    output_counter={}
    logs=None
    summary={}
    for folder in opts.dirs:
        protocol=runner.read_json(folder/"protocol.json")
        split=protocol["split"]
        if split=="NAVHARD":
            raise ValueError("This ablation estimates NAVTEST one-stage scores only")
        acceptance=runner.read_json(folder/"acceptance.json")
        if acceptance["status"]!="accepted":
            raise ValueError("Unaccepted input")
        raw_all=load_raw(folder)
        for cell in protocol["cells"]:
            if cell in raw_metrics:
                continue
            expected=pd.read_csv(folder/f"{cell}.csv.gz",dtype={"token":str}).set_index("token").sort_index()
            raw=raw_all[raw_all.cell==cell].set_index("token",drop=False).sort_index()
            raw.index.name="row_token"  # disambiguate sorting for the official mapping routine
            if len(expected)!=len(raw):
                raise ValueError("Token rank mismatch")
            comp,bounds=decompose(raw,split)
            if logs is None:
                logs=raw.log_name.copy()
            elif not logs.equals(raw.log_name):
                raise ValueError("Paired alignment differs")
            ablations[cell]=score_changes(raw,comp,expected)
            raw_metrics[cell]=pair_metrics(comp)
            # Preserve raw RMS values and all 16 co-failure patterns for independent checks.
            comp.reset_index(drop=True).to_csv(opts.output/f"rms-{cell}.csv.gz",index=False,compression="gzip")
            output_counter[cell]=np.bincount(comp.fail_mask,minlength=16).tolist()
            summary[cell]={key:dict(zip(("p50","p90","p99"),np.quantile(comp[key],[.5,.9,.99]).tolist()))
                           for key in FIELDS}
            print(f"Audited {cell}, {len(comp)} adjacent pairs",flush=True)
    effects(ablations,logs.to_numpy()).to_csv(opts.output/"score-ablation.csv",index=False)
    pair_logs=logs.loc[raw_metrics["aa"].index].to_numpy()
    effects(raw_metrics,pair_logs).to_csv(opts.output/"ec-gates.csv",index=False)
    meta=dict(status="accepted",bounds=dict(zip(FIELDS,bounds,strict=True)),field_bits=list(FIELDS),
              cells=list(raw_metrics),pairs=len(pair_logs),pair_logs=len(set(pair_logs)),patterns=output_counter,
              rms_quantiles=summary,statistic="paired 5000-log bootstrap; distributing each failed pair equally among its violated gates is a descriptive breakdown")
    (opts.output/"ec-audit.json").write_text(json.dumps(meta,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
