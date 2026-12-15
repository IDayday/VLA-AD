"""Confirm separately fitted ReCogDrive temporal corrections on held-out TEST."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import infer
import score_public as engine
sys.path.insert(0,str(infer.ROOT/"src/calibration"))
from policy import retime_plan
sys.path.insert(0,str(infer.ROOT/"src/v2"))
from contrast import estimate
from recordings import session

NAMES={"own_phase":"phase","own_unpaired":"unpaired","own_constant":"constant","own_reverse":"reverse",
       "own_exact":"exact","own_actual":"actual","qwen_phase":"phase","qwen_unpaired":"unpaired","matched_phase":"phase","matched_unpaired":"unpaired"}
ARMS=(*engine.ARMS,*NAMES)


def comparisons(frames,metrics,output):
    groups=np.array([session(x) for x in frames["aa"].log_name])
    effects=[]
    for metric in metrics:
        values={key:x[metric].to_numpy(float)*100 for key,x in frames.items()}
        targets=dict(values)
        for name in values:
            for ref in ("aa","bb","ba","anchored","rlsmooth","posavg","retime","own_unpaired","qwen_phase","qwen_unpaired","matched_phase","matched_unpaired"):
                if name!=ref:
                    targets[f"{name}_minus_{ref}"]=values[name]-values[ref]
        aa,ab,ba,bb=(values[key] for key in ("aa","ab","ba","bb"))
        targets.update(geometry=(ba-aa+bb-ab)/2,clock=(ab-aa+bb-ba)/2,interaction=bb-ab-ba+aa)
        point,low,high,obs,n_groups=estimate(np.column_stack(list(targets.values())),groups)
        effects.extend(dict(metric=metric,quantity=name,mean=point[i],low=low[i],high=high[i],scenes=int(obs[i]),
                            recordings=int(n_groups[i])) for i,name in enumerate(targets))
    pd.DataFrame(effects).to_csv(output/"recording-effects.csv",index=False)


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--own-fit",type=Path,required=True)
    p.add_argument("--qwen-fit",type=Path,required=True)
    p.add_argument("--matched-fit",type=Path,required=True)
    p.add_argument("--diagnostic-only",action="store_true")
    args,rest=p.parse_known_args()
    n=rest[rest.index("--name")+1]
    out=infer.ROOT/"results/public_recog"/n
    out.mkdir(exist_ok=True,parents=True)
    source={}
    for key,path in (("own",args.own_fit),("qwen",args.qwen_fit),("matched",args.matched_fit)):
        meta=json.loads(path.read_bytes())
        if meta["status"]!="accepted" or meta["split"]!="TUNE" or meta["policy_sha256"]!=infer.filehash(infer.ROOT/"src/calibration/policy.py"):
            raise ValueError("Incorrect input calibration provenance")
        if key=="own" and not args.diagnostic_only and (meta["seed"],meta["scenes"],meta["original_sessions"])!=(20261202,4096,32):
            raise ValueError("Independent ReCogDrive calibration required")
        if key=="matched" and not args.diagnostic_only and (meta["seed"],meta["scenes"],meta["original_sessions"])!=(20261122,4096,32):
            raise ValueError("Matched Qwen calibration required")
        source[key]=meta
    if args.diagnostic_only and "dsw" not in n:
        raise ValueError("Repeated template smoke only allowed in DSW output")
    binding=dict(status="frozen",own=infer.filehash(args.own_fit),qwen=infer.filehash(args.qwen_fit),
                 matched=infer.filehash(args.matched_fit),cells=NAMES,smoke=args.diagnostic_only,source=infer.filehash(Path(__file__)))
    target=out/"calibration-binding.json"
    if target.exists() and json.loads(target.read_bytes())!=binding:
        raise ValueError("Changed fit, independent comparison, or code")
    infer.write(target,binding)
    calibrated={name:np.asarray(source[name.split("_")[0]]["coefficients"][which])
                for name,which in NAMES.items() if name!="own_exact" or "exact" in source["own"]["coefficients"]}
    original_bank=engine.bank
    def make_bank(a,b,twist):
        return {**original_bank(a,b,twist),
                **{name:retime_plan(b,coef)[0] for name,coef in calibrated.items()}}
    engine.bank=make_bank
    engine.ARMS=tuple(arm for arm in ARMS if arm!="own_exact" or arm in calibrated)
    engine.uncertainties=comparisons
    sys.argv=[sys.argv[0],*rest]
    engine.main()


if __name__=="__main__":
    main()
