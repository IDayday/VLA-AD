"""Transfer relative pace while preserving the receiving checkpoint's own route and range."""
import argparse
import json
import gzip
import pickle
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import infer
import score_public as engine
from operators import compose
sys.path.insert(0,str(infer.ROOT/"src/v2"))
from contrast import estimate
from recordings import session

ARMS=("aa","ab","ba","bb","aab","bba")


def pure(geometry,donor):
    root=np.zeros((1,2))
    own=np.linalg.norm(np.diff(np.vstack((root,geometry[:,:2])),axis=0),axis=1)
    source=np.linalg.norm(np.diff(np.vstack((root,donor[:,:2])),axis=0),axis=1)
    reach=own.sum()
    increments=source*(reach/source.sum()) if source.sum()>1e-10 else np.full_like(source,reach/len(source))
    if np.cumsum(increments).max()>reach+1e-9 or abs(increments.sum()-reach)>1e-9:
        raise ValueError("Temporal transplant exceeds its receiving route's native support")
    # The public simulator receives only the eight re-timed knot positions. Arc length here
    # means source-path parameter distance, not the sum of new chords between sparse knots.
    return compose(geometry,donor,distance=reach)


def make_bank(a,b,twist):
    return {"aa":a,"bb":b,"aab":pure(a,b),"bba":pure(b,a)}


def bootstrap(final,metrics,out):
    logs=np.array([session(x) for x in final["aa"].log_name])
    rows=[]
    for metric in metrics:
        v={k:f[metric].to_numpy(dtype=float)*100 for k,f in final.items()}
        values=dict(v)
        values["aab_minus_aa"]=v["aab"]-v["aa"]
        values["bba_minus_bb"]=v["bba"]-v["bb"]
        values["bb_minus_bba"]=v["bb"]-v["bba"]
        values["bb_minus_aa"]=v["bb"]-v["aa"]
        values["mean_B_pace_minus_A_on_two_native_contexts"]=(v["aab"]-v["aa"]+v["bb"]-v["bba"])/2
        m,lo,hi,n,c=estimate(np.column_stack(list(values.values())),logs)
        rows.extend(dict(metric=metric,quantity=name,mean=m[i],low=lo[i],high=hi[i],
                         scenes=int(n[i]),recordings=int(c[i])) for i,name in enumerate(values))
    pd.DataFrame(rows).to_csv(out/"recording-effects.csv",index=False)


def subset_effects(final,metrics,out,inference):
    from pace_support import audit
    native=audit(inference,out/"native-support.json",per_token=True)
    reference=final["aa"]
    native_frame=pd.DataFrame.from_dict(native,orient="index").loc[reference.index]
    small=(native_frame.abs()<=.05+1e-12).all(axis=1)
    native_frame["both_within_5cm"]=small
    masks={"full":pd.Series(True,index=reference.index),"current_within_5cm":small}
    if "two_frame_extended_comfort" in metrics:
        from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
        records=[]
        for path in sorted((out/"raw").glob("*.pkl.gz")):
            for r in pickle.loads(gzip.decompress(engine.v2.file_bytes(path))):
                if r["cell"]=="aa":
                    records.append({k:r[k] for k in ("token","log_name","frame_type","start_time")})
        mapping=infer_start_adjacent_mapping(pd.DataFrame(records))
        if set(mapping)!=set(reference.index[reference.two_frame_extended_comfort.notna()]):
            raise ValueError("Official EC mapping or valid-pair cohort changed")
        has_prev=reference.index.isin(mapping)
        neighbor_ok=pd.Series([bool(small.at[mapping[t]]) if t in mapping else True for t in reference.index],
                              index=reference.index)
        masks["current_and_available_previous_within_5cm"]=small & neighbor_ok
        native_frame["previous_token"]=[mapping.get(t) for t in reference.index]
        native_frame["both_within_5cm_with_available_previous"]=small&neighbor_ok
    native_frame.index.name="token"
    native_frame.to_csv(out/"native-chord-by-token.csv.gz",compression="gzip")
    logs=np.array([session(x) for x in reference.log_name])
    result=[]
    for metric in metrics:
        values={cell:frame[metric].to_numpy(dtype=float)*100 for cell,frame in final.items()}
        comparisons={"aab_minus_aa":values["aab"]-values["aa"],"bba_minus_bb":values["bba"]-values["bb"],
                     "bb_minus_bba":values["bb"]-values["bba"]}
        for label,mask in masks.items():
            selected=np.asarray(mask) & np.isfinite(comparisons["aab_minus_aa"])
            matrix=np.column_stack(list(comparisons.values()))[selected]
            if len(matrix):
                mean,lo,hi,n,c=estimate(matrix,logs[selected])
            else:
                mean=lo=hi=np.full(len(comparisons),np.nan)
                n=c=np.zeros(len(comparisons),dtype=int)
            for i,key in enumerate(comparisons):
                result.append(dict(metric=metric,subset=label,quantity=key,mean=mean[i],low=lo[i],high=hi[i],
                                   scenes=int(n[i]),sessions=int(c[i]),available_before_metric=int(np.asarray(mask).sum())))
    pd.DataFrame(result).to_csv(out/"chord-sensitivity.csv",index=False)


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--baseline",required=True,type=Path)
    args,remaining=p.parse_known_args()
    name=remaining[remaining.index("--name")+1]
    out=infer.ROOT/"results/public_recog"/name
    file=args.baseline/"acceptance.json"
    receipt=json.loads(file.read_bytes())
    if receipt["status"]!="accepted" or not set(("aa","ab","ba","bb"))<=set(receipt["cells"]):
        raise ValueError("Matched official reference must be complete")
    out.mkdir(parents=True,exist_ok=True)
    binding=dict(reference=str(args.baseline),reference_sha256=infer.filehash(file),
                 source_sha256=infer.filehash(Path(__file__)),cells=ARMS)
    contract=out/"native-pace-binding.json"
    if contract.exists() and json.loads(contract.read_bytes())!=json.loads(json.dumps(binding)):
        raise ValueError("Changed reference or pace transplant")
    infer.write(contract,binding)
    engine.ARMS=ARMS
    engine.bank=make_bank
    engine.controls=lambda b:{}
    engine.clock_bank=lambda a,b,twist:{}
    def analyze(final,metrics,dest):
        bootstrap(final,metrics,dest)
        subset_effects(final,metrics,dest,Path(remaining[remaining.index("--input")+1]))
    engine.uncertainties=analyze
    sys.argv=[sys.argv[0],*remaining]
    engine.main()
    errors={}
    for cell in ("aa","ab","ba","bb"):
        def read(path):
            return pd.read_csv(path/f"{cell}.csv.gz",dtype={"token":str}).set_index("token").sort_index()
        old,new=read(args.baseline),read(out)
        cols=[x for x in new if x!="log_name"]
        if not old.index.equals(new.index) or not np.allclose(old[cols],new[cols],equal_nan=True,atol=1e-10,rtol=0):
            raise ValueError(f"Original or previously computed crossed scores have drifted: {cell}")
        errors[cell]=float(np.nanmax(abs(old[cols].to_numpy()-new[cols].to_numpy())))
    infer.write(out/"pace-acceptance.json",dict(status="accepted",matched_reference_max_error=errors,
                scenes=receipt['scenes'],interventions=["A geometry with A native range and B pace",
                                                        "B geometry with B native range and A pace"]))


if __name__=="__main__":
    main()
