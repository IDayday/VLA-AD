"""Decompose the change in same-time, adjacent-plan feature disagreement."""
import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/v2"))
from contrast import estimate
from recordings import session
from ec import runner,FIELDS


def states(source,arms):
    frames=defaultdict(list)
    for p in sorted((source/"raw").glob("*.pkl.gz")):
        data=runner.file_bytes(p)
        mark=p.with_suffix(".json")
        if not mark.exists():
            mark=p.with_suffix("").with_suffix(".json")
        receipt=runner.read_json(mark)
        sha=receipt.get("sha256",receipt.get("score_sha256"))
        if runner.digest(data)!=sha:
            raise ValueError("Corrupt native states")
        for row in pickle.loads(gzip.decompress(data)):
            cell=row.get("cell",row.get("arm"))
            if cell in arms:
                frames[cell].append({key:row[key] for key in ("token","log_name","start_time","frame_type","ego_simulated_states")})
    return {cell:pd.DataFrame(v).set_index("token",drop=False) for cell,v in frames.items()}


def audit(source,output,comparisons):
    sys.path.insert(0,str(runner.HELPER))
    from score import runtime
    runtime(2)
    os.environ["NAVSIM_EXP_ROOT"]=str(output)
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as metric
    arms=set(c for pair in comparisons for c in pair)
    frames=states(source,arms)
    if set(frames)!=arms:
        raise ValueError(f"Missing native states {arms-set(frames)}")
    first=frames[comparisons[0][0]]
    for f in frames.values():
        f.index.name="row_token"
        if not f.index.is_unique or set(f.index)!=set(first.index):
            raise ValueError("Native state cohort mismatch")
    official_bits={}
    for arm in arms:
        path=source/f"{arm}.csv.gz"
        official_bits[arm]=pd.read_csv(path,usecols=["token","two_frame_extended_comfort"],dtype={"token":str}).set_index("token")
    grouped=defaultdict(list)
    for a,b in infer_start_adjacent_mapping(first).items():
        gap=first.at[a,"start_time"]-first.at[b,"start_time"]
        if not 0<gap<0.55:
            raise ValueError(f"Invalid observed frame overlap {gap=}")
        grouped[round(gap/.1)].append((a,b))
    bounds=[getattr(metric,key+"_threshold") for key in FIELDS]
    outputs=defaultdict(list)
    max_error=0.
    for overlap,all_pairs in grouped.items():
        for idx in range(0,len(all_pairs),256):
            batch=all_pairs[idx:idx+256]
            tokens=[a for a,b in batch]
            extracted={}
            for cell,frame in frames.items():
                now=np.stack([frame.at[a,"ego_simulated_states"][:-overlap] for a,b in batch])
                prev=np.stack([frame.at[b,"ego_simulated_states"][overlap:] for a,b in batch])
                t=np.arange(now.shape[1])*.1
                curr=metric.extract_features(now,t)
                last=metric.extract_features(prev,t)
                # Normalize by each official RMS gate; every squared value is dimensionless.
                curr=np.stack([curr[k]/bl for k,bl in zip(FIELDS,bounds)],axis=1)
                last=np.stack([last[k]/bl for k,bl in zip(FIELDS,bounds)],axis=1)
                exact=np.all(np.sqrt(np.mean((curr-last)**2,axis=2))<=1,axis=1)
                if not np.array_equal(exact,official_bits[cell].loc[tokens].to_numpy().ravel()):
                    raise ValueError(f"Extracted physical features do not reproduce official {cell} EC")
                extracted[cell]=(curr,last)
            for base,variant in comparisons:
                b_now,b_prev=extracted[base]
                h_now,h_prev=extracted[variant]
                native=b_now-b_prev
                changed=h_now-h_prev
                current_delta,previous_delta=h_now-b_now,h_prev-b_prev
                edit=current_delta-previous_delta
                native_power=(native**2).mean(axis=2)
                changed_power=(changed**2).mean(axis=2)
                variance=(edit**2).mean(axis=2)
                alignment=2*(native*edit).mean(axis=2)
                observed=changed_power-native_power
                error=float(abs(observed-variance-alignment).max())
                max_error=max(max_error,error)
                if not np.allclose(observed,variance+alignment,rtol=1e-10,atol=1e-10):
                    raise ValueError(f"Squared revision identity failed: {error}")
                levels=(current_delta**2+previous_delta**2).mean(axis=2)
                cross=2*(current_delta*previous_delta).mean(axis=2)
                if not np.allclose(variance,levels-cross,atol=1e-10,rtol=1e-10):
                    raise ValueError("Correction cross-time covariance identity failed")
                for col,k in enumerate(FIELDS):
                    tab=pd.DataFrame(dict(token=tokens,previous=[b for a,b in batch],
                        segment=[first.at[a,"log_name"] for a in tokens],original_rms2=native_power[:,col],
                        changed_rms2=changed_power[:,col],observed_change=observed[:,col],
                        revision_of_correction=variance[:,col],alignment_with_original=alignment[:,col],
                        sum_correction_level_power=levels[:,col],cross_time_alignment=cross[:,col],
                        correction_alone_fails=(variance[:,col]>1).astype(float)))
                    outputs[(base,variant,k)].append(tab)
    rows=[]
    for (base,variant,k),chunks in outputs.items():
        tab=pd.concat(chunks,ignore_index=True)
        cols=tab.columns[3:]
        labels=np.array([session(n) for n in tab.segment])
        point,low,high,n,logs=estimate(tab[cols].to_numpy(),labels)
        for i,key in enumerate(cols):
            rows.append(dict(baseline=base,variant=variant,feature=k,quantity=key,mean=point[i],low=low[i],
                             high=high[i],pairs=int(n[i]),recordings=int(logs[i])))
        tab.to_csv(output/f"{base}-{variant}-{k}.csv.gz",index=False,compression="gzip")
    pd.DataFrame(rows).to_csv(output/"revision-effects.csv",index=False)
    runner.atomic(output/"revision-audit.json",runner.encoded(dict(status="accepted",pairs=sum(map(len,grouped.values())),
                    cells=sorted(arms),tests=comparisons,thresholds=dict(zip(FIELDS,bounds)),max_identity_error=max_error,
                    confidence="5000 complete-recording clusters; aligned pairs equally weighted",units="squared RMS divided by threshold squared, correction_alone_fails is an empirical fraction")))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--comparisons",nargs="+",required=True,help="Each pair is base:variant")
    args=p.parse_args()
    if runner.read_json(args.source/"acceptance.json")["status"]!="accepted":
        raise ValueError("Input run requires official acceptance")
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ["MPLCONFIGDIR"]=str(args.output/"cache")
    os.environ["XDG_CACHE_HOME"]=str(args.output/"cache")
    audit(args.source,args.output,[tuple(pair.split(":")) for pair in args.comparisons])


if __name__=="__main__":
    main()
